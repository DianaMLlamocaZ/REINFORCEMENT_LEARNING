# Archivos
- **[actor.py](./actor.py):**
  - Contiene la arquitectura (en Pytorch) del *actor model* que se encarga de seleccionar una acción a través del sampling de una distribución categórica (*stochasthic model*).
- **[critic.py](./critic.py):**
  - Contiene la arquitectura (en Pytorch) del *critic model* y representa la *value function*.
- **[training.py](./training.py):**
  - Archivo que contiene el código del entrenamiento conjunto de ambos modelos.
- **[testing.py](./testing.py):**
  - Archivo que contiene el código para el *testing* del *actor model* (en 'n' episodios) luego del entrenamiento.
