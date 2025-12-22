# Archivos
- **[actor.py](./actor.py):**
  - Contiene la arquitectura (en Pytorch) del *actor model* que se encarga de seleccionar una acción a través del sampling de una distribución categórica (*stochasthic model*).
- **[critic.py](./critic.py):**
  - Contiene la arquitectura (en Pytorch) del *critic model* y representa la *value function*.
- **[training.py](./training.py):**
  - Archivo que contiene el código del entrenamiento conjunto de ambos modelos.
- **[testing.py](./testing.py):**
  - Archivo que contiene el código para el *testing* del *actor model* (en 'n' episodios).

# Descripción
- En esta implementación, utilicé el método *Actor-Critic* en el *environment* Lunar Lander.
- Utilicé 2 redes, actor y critic, donde el primero selecciona la acción, y el segundo evalúa dicha decisión.
- Advantage function:
  - Para evitar la gran varianza e inestabilidad del gradiente durante el entrenamiento, utilicé una *advantage function*, específicamente el 'TD-Error'. 

<p align="center">
  <img src="./IMGS/LunarLander.png" width="300">
  <img src="./IMGS/Actor-Critic.jpg" width="300">
  <img src="./IMGS/AdvantageFunction.JPG" width="300">
</p>

# Arquitectura


# Entrenamiento


# Testing
