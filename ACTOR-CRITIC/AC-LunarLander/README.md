# Archivos
- **[actor.py](./actor.py):**
  - Contiene la arquitectura (en Pytorch) del *actor model* que se encarga de seleccionar una acción a través del sampling de una distribución categórica (*stochastic policy*).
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
- **Actor:**
  - 3 capas lineales + activation functions:
      - 2 *layers* seguidas por la *ReLU function*, y 1 *layer* seguida por la *SoftMax function*, necesarias para introducir no linealidad y tener una distribución categórica en la última capa.
- **Critic:**
  - 3 capas lineales + activation functions:
      - 2 *layers* seguidas por la *ReLU function* y 1 *final layer* (con una neurona) que representa el *state value* V(s).

# Entrenamiento
- **Losses:**
  - **Actor Loss:**
    <div>
      <img src="./IMGS/ActorLoss.png">
    </div>

  - **Critic Loss:**
    <div>
      <img src="./IMGS/CriticLoss.png">
    </div>

- **Normalización de rewards:**
  - Durante el entrenamiento, realicé la normalización de *rewards* para que estén en un rango pequeño y evitar la desestabilización del entrenamiento (lo cual llevó a buenos resultados cuando se compara el entrenamiento con *rewards* no normalizadas):

- **NOTA:**
  - Los gradientes de los parámetros son calculados al terminar un episodio. Es decir, utilicé la media (*average*) de ambas *losses* en un *episode* para actualizar los pesos. 

# Testing
- A continuación, muestro al agente en 5 episodios de test:

  <div align="center">
  <table>
    <tr>
      <td align="center" style="vertical-align: middle;">
        <img src="./IMGS/lunar_lander.gif" width="300px" />
      </td>
      <td align="center" style="vertical-align: middle;">
        <img src="./IMGS/MeanRewards.JPG" width="300px" />
      </td>
    </tr>
  </table>
</div>

- **NOTA:** El *'reward final'* (que se ve en la imagen) es el **promedio** de rewards del total episodios.
- Clickea sobre el GIF para ver el *testing* del agente durante los episodios.
