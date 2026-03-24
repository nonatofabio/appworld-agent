"""Subprocess LLM caller — runs outside freezegun's time patching."""
import json
import sys
import boto3
import os

region = os.environ.get("AWS_REGION", "us-east-1")
model_id = os.environ.get("MODEL_ID", "amazon.nova-micro-v1:0")

client = boto3.client("bedrock-runtime", region_name=region)

request = json.loads(sys.stdin.read())
response = client.converse(
    modelId=model_id,
    system=request["system"],
    messages=request["messages"],
    inferenceConfig=request.get("inferenceConfig", {"maxTokens": 2048, "temperature": 0}),
)
text = response["output"]["message"]["content"][0]["text"]
print(text)
