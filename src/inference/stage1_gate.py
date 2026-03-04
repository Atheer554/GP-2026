import torch
import timm
from PIL import Image
from torchvision import transforms

from src.utils.config import CHECKPOINTS_DIR

_tfm = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.5,0.5,0.5), std=(0.5,0.5,0.5)),
])

def load_model(device):
    model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=1)
    ckpt = torch.load(CHECKPOINTS_DIR / "stage1_best.pt", map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval().to(device)
    return model

@torch.no_grad()
def predict(image_path, threshold=0.5):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(device)

    img = Image.open(image_path).convert("RGB")
    x = _tfm(img).unsqueeze(0).to(device)

    logit = model(x)
    prob = torch.sigmoid(logit).item()

    pred = "tumor" if prob >= threshold else "normal"
    return pred, prob

if __name__ == "__main__":
    # put any image path here to test
    test_path = r"C:\Users\USER\Desktop\breast-ai-pipeline\data\source\Dataset_BUSI_with_GT\normal\normal (3).png"
    pred, prob = predict(test_path)
    print(pred, prob)
