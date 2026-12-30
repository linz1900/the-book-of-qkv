from solution import pack
import torch
def test_inter_document_isolation():
    for start in [[4,5],[1,2]]:
        row=pack([start,[8,9,2]],5,pad_id=9)
        w=row['allowed'][0,0].float()
        y=w@row['input_ids'][0].float()/w.sum(1)
        torch.testing.assert_close(y[2:],torch.tensor([8.,8.5,19/3]))
