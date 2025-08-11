import boto3
import os
import json

class SageMakerClient:
    def __init__(self):
        self.client = boto3.client("sagemaker-runtime", region_name=os.getenv("AWS_REGION", "us-east-1"))
        self.endpoint = os.getenv("SAGEMAKER_ENDPOINT", "WhisperEndpoint")

    def transcribe(self, payload: bytes) -> dict:
        response = self.client.invoke_endpoint(
            EndpointName=self.endpoint,
            ContentType="audio/webm",
            Body=payload
        )
        return json.loads(response["Body"].read().decode("utf-8"))
