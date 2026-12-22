# Image classifier API

A PyTorch CNN trained on Fashion-MNIST, served with FastAPI, containerized with Docker, and deployed on Google Cloud Run.

**Live demo:** https://ml-cloud-api-qen7ydcnda-el.a.run.app/docs

## How it works

```
Client → Cloud Run (Docker container) → FastAPI → PyTorch model
```

The client uploads an image to `POST /predict`. FastAPI converts it to grayscale, resizes it to 28×28, and passes it to a small CNN (two convolutional layers and one linear layer, 20,490 parameters). The API returns the most likely class and its softmax score. The model is loaded once at startup, and its weights (`model.pt`) ship inside the container.

The ten classes are T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, and Ankle boot.

## Tech stack

- Python 3.12
- PyTorch and torchvision (CPU builds)
- FastAPI and Uvicorn
- uv for dependency management
- Docker
- Google Cloud Run and Cloud Build

## API usage

```bash
curl -X POST "https://ml-cloud-api-qen7ydcnda-el.a.run.app/predict" \
  -F "file=@ankle_boot.png"
```

Replace `ankle_boot.png` with your own image. Sample response, for an ankle boot from the test set:

```json
{
  "prediction": "Ankle boot",
  "confidence": 0.9979038238525391
}
```

A file that isn't a valid image returns a `400` error. You can also try the endpoint in the browser from the [`/docs`](https://ml-cloud-api-qen7ydcnda-el.a.run.app/docs) page.

## Run locally

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python train.py
uv run uvicorn main:app --reload
```

Then open http://localhost:8000/docs.

Training is optional, since a trained `model.pt` is included. Running `train.py` downloads Fashion-MNIST to `data/`, trains for 5 epochs, and overwrites `model.pt`.

## Run with Docker

```bash
docker build -t ml-cloud-api .
docker run --rm -p 8000:8000 ml-cloud-api
```

## Deploy

```bash
gcloud run deploy ml-cloud-api \
  --source . \
  --region asia-south1 \
  --port 8000 \
  --memory 1Gi \
  --max-instances 2 \
  --allow-unauthenticated
```

- `--source .` uploads the code and builds the image from the `Dockerfile` with Cloud Build.
- `--port 8000` matches the port Uvicorn listens on (Cloud Run defaults to 8080).
- `--memory 1Gi` leaves room for PyTorch (the default is 512 MiB).
- `--max-instances 2` limits scaling, which helps keep costs down.
- `--allow-unauthenticated` makes the API public.

## Results and limitations

The model reaches **89.6% accuracy** on the 10,000-image Fashion-MNIST test set. Accuracy varies by class: ankle boots are the easiest at 98.8%, while shirts are the hardest at 66.8%.

- **It only works well on images that look like Fashion-MNIST:** small, grayscale, with one light item on a dark background. Ordinary photos, especially on a white background, are unlike anything it saw in training.
- **Confidence scores aren't calibrated.** Given a screenshot, the model answered "Bag" with 99.7% confidence. It has no "none of these" option, so it must pick one of the ten classes, and a high softmax score doesn't mean the input is something it recognizes.

## Engineering notes

- Switched to CPU-only PyTorch, shrinking the image from 3.2 GB to 320 MB. Cloud Run serves this model on CPU, so the CUDA libraries were dead weight.
- The `Dockerfile` installs dependencies before copying the app code, so code changes don't trigger a reinstall.
