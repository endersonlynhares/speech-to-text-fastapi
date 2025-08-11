import asyncio
from fastapi import UploadFile
from source.clients.sagemaker_client import SageMakerClient
from source.helpers.similarity import calculate_semantic_similarity, calculate_phonetic_similarity
from source.helpers.feedback_generator import generate_feedback
from source.helpers.text_utils import preprocess_text, get_fixed_parts, contains_profanity, censor_profanity, calculate_fixed_similarity, anchors_match_exact
from source.data.feedback_messages import FEEDBACK_MESSAGES
import io, struct, asyncio

class TranscriptionService:
    def __init__(self):
        self.sagemaker = SageMakerClient()

    def _silent_wav_bytes(self, duration_ms: int = 600, sample_rate: int = 16000) -> bytes:
        n = int(sample_rate * duration_ms / 1000)
        data = (b"\x00\x00") * n
        buf = io.BytesIO()
        write = buf.write
        write(b"RIFF")
        write(struct.pack("<I", 36 + len(data)))
        write(b"WAVEfmt ")
        write(struct.pack("<IHHIIHH", 16, 1, 1, sample_rate, sample_rate * 2, 2, 16))
        write(b"data")
        write(struct.pack("<I", len(data)))
        write(data)
        return buf.getvalue()

    async def warmup(self) -> None:
        wav = self._silent_wav_bytes()
        try:
            await asyncio.to_thread(self.sagemaker.transcribe, wav)
        except Exception as e:
            print(f"[warmup] falhou: {e}")

    async def process_audio(self, file: UploadFile, target_text: str):
        audio_bytes = await file.read()

        result = self.sagemaker.transcribe(audio_bytes)
        transcription = result.get("text", "").strip()

        target_clean = preprocess_text(target_text)
        transcribed_clean = preprocess_text(transcription)

        if contains_profanity(transcribed_clean) or not transcribed_clean:
            return {
                "score": 0,
                "feedback": FEEDBACK_MESSAGES["invalid"],
                "transcript": censor_profanity(transcribed_clean) or "Não há transcrição disponível."
            }

        phonetic_score, semantic_score = await asyncio.gather(
            asyncio.to_thread(calculate_phonetic_similarity, transcribed_clean, target_clean),
            asyncio.to_thread(calculate_semantic_similarity, transcribed_clean, target_clean),
        )

        final_score = phonetic_score * 0.40 + semantic_score * 0.60
        feedback = generate_feedback(final_score)

        if "..." in target_text:
            fixed_parts = get_fixed_parts(target_text)
            print("ANCHORS:", fixed_parts, "MATCH:", anchors_match_exact(transcribed_clean, fixed_parts, True))


            if anchors_match_exact(transcribed_clean, fixed_parts, require_word_in_gap=True):
                return {
                    "score": 100.0,
                    "feedback": FEEDBACK_MESSAGES["wildcard_match"],
                    "transcript": transcribed_clean
                }

            fixed_score = calculate_fixed_similarity(transcribed_clean, fixed_parts)
            return {
                "score": round(fixed_score * 100, 2),
                "feedback": FEEDBACK_MESSAGES["wildcard_mismatch"] if fixed_score < 0.7 else FEEDBACK_MESSAGES["wildcard_match"],
                "transcript": transcribed_clean
            }

        return {
            "score": round(final_score * 100, 2),
            "feedback": feedback,
            "transcript": transcribed_clean,
        }
