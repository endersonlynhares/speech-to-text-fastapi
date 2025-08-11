from source.data.feedback_messages import FRASES_REPROVADO, FRASES_QUASE_LA, FRASES_APROVADO_PODE_MELHORAR, FRASES_APROVADO_BOM_DESEMPENHO
import random

def generate_feedback(score: float) -> dict:
    if score < 0.5:
        return {"status": "Reprovado", "message": random.choice(FRASES_REPROVADO)}
    elif score < 0.6:
        return {"status": "Quase lá", "message": random.choice(FRASES_QUASE_LA)}
    elif score < 1.0:
        return {"status": "Aprovado (Pode melhorar)", "message": random.choice(FRASES_APROVADO_PODE_MELHORAR)}
    else:
        return {"status": "Aprovado (Bom desempenho)", "message": random.choice(FRASES_APROVADO_BOM_DESEMPENHO)}
