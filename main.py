import io
from typing import Annotated

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

from model import CLASS_NAMES, FashionCNN

model = FashionCNN()
model.load_state_dict(torch.load("model.pt", map_location="cpu"))
model.eval()

app = FastAPI()


@app.get("/")
def home():
    return {"message": "hello"}


@app.get("/greet/{name}")
def greet(name: str):
    return {"message": f"hello {name}"}

@app.post("/predict")
async def predict(file: Annotated[UploadFile, File()]):
    # 1. read the uploaded bytes (remember: await)
    contents = await file.read()

    # 2. open them as a PIL image (io.BytesIO wraps bytes so PIL can read them),
    #    convert to grayscale "L", resize to 28x28
    try:
        image = Image.open(io.BytesIO(contents)).convert("L").resize((28, 28))
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image")

    # 3. turn it into a tensor with transforms.ToTensor(),
    #    then add the batch dimension -> shape [1, 1, 28, 28]
    x = transforms.ToTensor()(image).unsqueeze(0)

    # 4. with torch.no_grad(): run the model, softmax the logits (dim=1)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)

    # 5. get the top probability and its class index, then return
    #    {"prediction": CLASS_NAMES[...], "confidence": ...}
    confidence, idx = probs.max(dim=1)
    return {"prediction": CLASS_NAMES[idx.item()], "confidence": confidence.item()}