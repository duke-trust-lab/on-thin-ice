from PIL import Image
import requests
from io import BytesIO
import boto3
import numpy as np


def load_image(
    source: str, source_type: str = "local", s3_bucket: str = None
) -> tuple[Image.Image, np.ndarray]:
    """
    Loads an image from a local path, URL, or S3 bucket.

    Args:
        source (str): The path, URL, or S3 key of the image.
        source_type (str): One of 'local', 'url', or 's3'.
        s3_bucket (str, optional): The S3 bucket name, required for 's3' source_type.

    Returns:
        A tuple containing the PIL Image in RGB format and its NumPy array representation.
    """
    if source_type == "url":
        response = requests.get(source)
        response.raise_for_status()
        image_pil = Image.open(BytesIO(response.content)).convert("RGB")
    elif source_type == "local":
        image_pil = Image.open(source).convert("RGB")
    elif source_type == "s3":
        if not s3_bucket:
            raise ValueError("s3_bucket is required for S3 source type.")
        s3 = boto3.client("s3")
        data = s3.get_object(Bucket=s3_bucket, Key=source)["Body"].read()
        image_pil = Image.open(BytesIO(data)).convert("RGB")
    else:
        raise ValueError(
            f"Invalid source_type: {source_type}. Choose from 'local', 'url', 's3'."
        )

    return image_pil, np.array(image_pil)
