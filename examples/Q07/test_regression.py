import pytest, torch
from types import SimpleNamespace
from solution import evaluate,train_with_accelerate

class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w=torch.nn.Parameter(torch.tensor(1.))
        self.seen=[]
    def forward(self,input_ids):
        if self.training:self.seen.extend(input_ids.flatten().tolist())
        return SimpleNamespace(loss=input_ids.float().mean()*self.w)
    def save_pretrained(self,folder,save_function):
        from pathlib import Path
        Path(folder).mkdir(parents=True,exist_ok=True)
        save_function(self.state_dict(),str(Path(folder)/'weights.pt'))

def test_weighted_evaluation():
    model=Tiny().eval()
    acc=SimpleNamespace(gather=lambda x:x,is_local_main_process=False)
    batch=[dict(input_ids=torch.tensor([[2.],[4.]])),dict(input_ids=torch.tensor([[9.]]))]
    assert evaluate(model,batch,acc)==5.
    assert not model.training
    with pytest.raises(ValueError,match="empty"):evaluate(model,[],acc)

def test_resume_skips_microbatches(tmp_path):
    from torch.utils.data import DataLoader
    loader=DataLoader([{"input_ids":torch.tensor([i])} for i in range(1,6)],batch_size=1)
    def run(resume):
        m=Tiny()
        opt=torch.optim.AdamW(m.parameters(),lr=.001)
        sched=torch.optim.lr_scheduler.LambdaLR(opt,lr_lambda=lambda _:1.)
        logs=train_with_accelerate(m,loader,loader,opt,sched,1,2,output_dir=str(tmp_path),
            save_steps=2,logging_steps=1,resume_from_checkpoint=resume)
        return m.seen,m.w.detach(),logs
    seen,w,logs=run(None)
    assert logs["train_loss"][0]==pytest.approx(1.5)
    assert seen==[1,2,3,4,5]
    tail,restored,_=run(str(tmp_path/"checkpoint-2"))
    assert tail==[5]
    torch.testing.assert_close(restored,w)
