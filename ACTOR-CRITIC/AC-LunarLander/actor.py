import torch
from torch.distributions import Categorical

class Actor(torch.nn.Module):
    def __init__(self,st_dim,act_dim,hid_size):
        super().__init__()
        #Layers and Act. Functions
        self.ln1=torch.nn.Linear(in_features=st_dim,out_features=hid_size)

        self.ln2=torch.nn.Linear(in_features=hid_size,out_features=hid_size)

        self.ln3=torch.nn.Linear(in_features=hid_size,out_features=act_dim)

        self.relu=torch.nn.ReLU()
        self.softmax=torch.nn.Softmax(dim=1)

    def forward(self,state):
        #Forward Pass
        x=self.ln1(state)
        x=self.relu(x)

        x=self.ln2(x)
        x=self.relu(x)

        x_logits=self.ln3(x)
        x_probs=self.softmax(x_logits)

        cat_dist=Categorical(x_probs)

        action=cat_dist.sample()
        log_action=cat_dist.log_prob(action)

        return action.item(),log_action

