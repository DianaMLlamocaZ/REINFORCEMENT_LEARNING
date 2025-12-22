import torch
import numpy as np
import gym
import cv2
from actor import Actor

#Environment
env=gym.make("LunarLander-v2",render_mode="rgb_array")

#Episodios
episodios=5 #10

#Actor
weights_actor=torch.load("./actor1.pth",weights_only=True)
actor=Actor(st_dim=env.observation_space.shape[0],act_dim=env.action_space.n,hid_size=64)
actor.load_state_dict(weights_actor)

#Rewards final
rewards_final=[]

#Episodios
steps=300

for episodio in range(episodios):
    state=env.reset()[0]
    end=False
    rewards_episodio_int=0
    #rewards_episodio_int=[]

    while not end:

        for step in range(steps):

            with torch.no_grad():
                action,_=actor(torch.tensor(state).unsqueeze(0))
                
            
            new_state,reward,terminated,truncated,info=env.step(action)
            
            state=new_state #actualizo el estado

            end=terminated or truncated


            rewards_episodio_int+=reward

            cv2.imshow("Game",env.render()[:,:,::-1])

            cv2.waitKey(10)
            tecla=cv2.waitKey(10)
            if tecla==ord("q"):
                break
            
            if end or step==(steps-1):
                end=True
                break
           
        

    print(f"Episodio {episodio} --> Reward episodio int: {rewards_episodio_int}")
    rewards_final.append(rewards_episodio_int)

print(f"Reward final: {np.mean(np.array(rewards_final))}")
