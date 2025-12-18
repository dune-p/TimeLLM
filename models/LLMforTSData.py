import torch
import torch.nn as nn
from transformers import BertModel, BertTokenizer

class LLMforTSData(nn.Module):
    def __init__(self, args, model_name='/workspace/pretrain/models/bert-base-uncased'):
        super().__init__()
        #self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.bert = BertModel.from_pretrained(model_name)
        self.projector = nn.Linear(args.d_model, self.bert.config.hidden_size)
        self.cls_head = nn.Sequential(
            nn.Linear(self.bert.config.hidden_size, args.d_model),
            nn.GELU(),
            nn.Linear(args.d_model, args.num_class)
        )

    def forward(self, ts_embeds):
        # encoded = self.tokenizer(descriptions, padding=True, truncation=True, return_tensors='pt')
        # input_ids = encoded['input_ids'].to(self.projector.weight.device)
        # attention_mask = encoded['attention_mask'].to(self.projector.weight.device)
        embeds = self.projector(ts_embeds)
        outputs = self.bert(inputs_embeds=embeds)
        # cls_embed = outputs.last_hidden_state[:, 0, :]  # [CLS]
        outputs = outputs.last_hidden_state
        return self.cls_head(outputs)