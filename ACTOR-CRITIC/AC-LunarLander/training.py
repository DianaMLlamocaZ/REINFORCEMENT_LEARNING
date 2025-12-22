import torch
import gym
import numpy as np
import cv2
from actor import Actor
from critic import Critic
from torch.autograd import Variable
from collections import deque

#Environment
env=gym.make("LunarLander-v2",render_mode="rgb_array",continuous=False)

#Actor y critic
actor=Actor(st_dim=env.observation_space.shape[0],act_dim=env.action_space.n,hid_size=64)
critic=Critic(st_dim=env.observation_space.shape[0],hid_size=64)

#Hiperparámetros
gamma=0.99

#Optimizers
opt_actor=torch.optim.Adam(actor.parameters(),lr=1e-3)
opt_critic=torch.optim.Adam(critic.parameters(),lr=1e-3)

#Episodios
episodios=1500

#Steps en el episodio
steps=700

#Rewards por ciclo
rewards_final=deque(iterable=[],maxlen=100)


#Training
for episodio in range(episodios):
    state=torch.from_numpy(env.reset()[0]) #torch.size([8])
    
    #advantage_values,logas_critic=[],[]
    #td_error,rewards_episodio=[],[]

    rewards_episodio=[]
    log_actions,v_states=[],[]
    
    end=False

    while not end:
        for step in range(steps):

            action,log_action=actor(state.unsqueeze(0)) #actor elige la acción

            new_state,reward,terminated,truncated,info=env.step(action) #se toma esa acción
          
            end=terminated or truncated #Aquí me aseguro de que el 'target' se calcule bien si es el último estado


            value_state=critic(state.unsqueeze(0)) #obtengo el value del state con el critic model


            #Almaceno las variables en las listas para calcular el loss y actualizar
            rewards_episodio.append(reward), log_actions.append(log_action),v_states.append(value_state)


            #Actualizo el estado
            state=torch.from_numpy(new_state)
                

            #Si el episodio termina por 'x' motivos
            if end:
                break


    rewards_tensor=torch.tensor(rewards_episodio).unsqueeze(1)

    log_actions_tensor=torch.stack(log_actions,dim=0)

    v_states_tensor=torch.stack(v_states,dim=0).squeeze(1)


    #Normalizar las rewards:
    rewards_mean,rewards_std=torch.mean(rewards_tensor,dim=0),torch.std(rewards_tensor,dim=0)
    rewards_tensor_norm=(rewards_tensor-rewards_mean)/(rewards_std+1e-8) #1e-8 para prevenir inestabilidades numéricas


    #Calculando el TD Error: TD Target - V(s)
    R=0
    rewards_norm_rev=torch.flip(rewards_tensor_norm,dims=[0]) 
    td_target=torch.zeros_like(rewards_norm_rev)
    
    for i,reward in enumerate(rewards_norm_rev):
        R=reward.item()+gamma*R
        td_target[i,:]=R
    
    #Invierto el td target, pues calculé inicialmente en 'reverse' para correctamente los valores
    td_target_final=torch.flip(td_target,dims=[0])
    

    #Advantage
    advantage=(td_target_final-v_states_tensor).detach()   
    
    td_error_final=torch.square(td_target_final-v_states_tensor)
    
    #Losses
    critic_loss=td_error_final.mean()
    actor_loss=-(log_actions_tensor*advantage).mean()
    
    #Reset gradientes
    opt_critic.zero_grad(),opt_actor.zero_grad()

    #Calculo los gradientes de los pesos de las redes en base al loss
    actor_loss.backward()
    critic_loss.backward()

 
    #Actualizo los pesos una vez que se calcularon sus gradientes
    opt_critic.step(),opt_actor.step()


    #rewards_final.append(np.mean(np.array(rewards_episodio))) #Media de los reward de 1 episodio
    rewards_final.append(np.sum(np.array(rewards_episodio)))
    
    
    if episodio%100==0 and episodio!=0:
        print(f"Episodio {episodio} --> Reward promedio: {np.mean(np.array(rewards_final))}")


#Guardar los modelos
torch.save(actor.state_dict(),"./actor1.pth")
torch.save(critic.state_dict(),"./critic1.pth")
