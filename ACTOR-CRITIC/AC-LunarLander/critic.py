import torch

class Critic(torch.nn.Module):
    def __init__(self,st_dim,hid_size):
        super().__init__()
        self.ln1=torch.nn.Linear(in_features=st_dim,out_features=hid_size)
        
        self.ln2=torch.nn.Linear(in_features=hid_size,out_features=hid_size)
        
        self.ln3=torch.nn.Linear(in_features=hid_size,out_features=1)

        self.relu=torch.nn.ReLU()
    
    def forward(self,state):
        x=self.ln1(state)
        x=self.relu(x)

        x=self.ln2(x)
        x=self.relu(x)

        v_s=self.ln3(x)

        return v_s
