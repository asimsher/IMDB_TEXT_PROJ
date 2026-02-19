from fastapi import FastAPI
import uvicorn
from pydantic import BaseModel
import torch
import torch.nn as nn
from torchtext.data import get_tokenizer




class SentimentClassifier(nn.Module):
  def __init__(self, vocab_size, embedding_dim=64, hidden_dim=128, output_dim=2):
    super().__init__()
    self.embedding = nn.Embedding(vocab_size, embedding_dim)
    self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True)
    self.fc = nn.Linear(hidden_dim, output_dim)

  def forward(self, x):
    x = self.embedding(x)
    _, (hidden, _) = self.lstm(x)
    return self.fc(hidden[-1])


vocab = torch.load('vocab_imdb (1).pth')
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
vocab_size = len(vocab)
model = SentimentClassifier(vocab_size=vocab_size)
model.state_dict(torch.load('model_IMDB (1).pth', map_location=device))
model.to(device)
news_app = FastAPI()

tokenizer = get_tokenizer('basic_english')

class TextSchema(BaseModel):
    word: str

def preprocess(text: str):
    tokens = text.lower().split()
    ids = [vocab[token] for token in tokens]
    return torch.tensor([ids], dtype=torch.int64, device=device)



@news_app.post('/predict/')
async def check_text(text: TextSchema):
    x = preprocess(text.word)
    with torch.no_grad():
        pred = model(x)
        result = torch.argmax(pred, dim=1).item()

    return {'label': 'possitive' if result == 1 else 'negative'}




if __name__ == '__main__':
    uvicorn.run(news_app, host='127.0.0.1', port=8001)