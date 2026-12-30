from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
import torch

def test_adamw_import_and_update():
    w=torch.nn.Parameter(torch.tensor([1.]))
    optimizer=AdamW([w],lr=1e-3)
    scheduler=get_linear_schedule_with_warmup(optimizer,0,2)
    w.square().sum().backward()
    optimizer.step()
    scheduler.step()
    assert w.item()<1 and scheduler.get_last_lr()[0]==.0005

def test_eval_subset_keeps_sample_tuples():
    from torch.utils.data import TensorDataset,Subset,DataLoader
    data=TensorDataset(torch.arange(24).view(12,2),torch.ones((12,2)),torch.arange(12))
    def collate(batch):
        ids,mask,label=zip(*batch)
        return torch.stack(ids),torch.stack(mask),torch.stack(label)
    for width in [4,8]:
        loader=DataLoader(Subset(data,range(8)),batch_size=width,collate_fn=collate)
        assert torch.cat([label for _,_,label in loader]).tolist()==list(range(8))
