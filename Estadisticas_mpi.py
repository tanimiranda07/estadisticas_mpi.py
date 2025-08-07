
from mpi4py import MPI
import numpy as np
import sys 

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

# Parámetro desde la línea de comandos
if len(sys.argv) != 2:
    if rank == 0:
        print("Uso: mpirun -np <num_procesos> python estadisticas_mpi.py <tamaño_arreglo>")
    exit()

N = int(sys.argv[1])

# Validación: N debe ser divisible entre el número de procesos
if N % size != 0:
    if rank == 0:
        print(f"Error: {N} no es divisible entre {size} procesos.")
    exit()

# Paso 1: Proceso 0 crea el arreglo
if rank == 0:
    arreglo = np.random.uniform(0, 100, N)
else:
    arreglo = None

# Paso 2: Broadcast para que todos conozcan N
arreglo_size = comm.bcast(N, root=0)

# Paso 3: Scatter – dividir el arreglo
sub_arreglo = np.empty(N // size, dtype='d')  # d = double
comm.Scatter(arreglo, sub_arreglo, root=0)

# Paso 4: Cada proceso calcula sus estadísticas locales
min_local = np.min(sub_arreglo)
max_local = np.max(sub_arreglo)
avg_local = np.mean(sub_arreglo)

# Paso 5: Reduce – obtener valores globales en el root
min_global = comm.reduce(min_local, op=MPI.MIN, root=0)
max_global = comm.reduce(max_local, op=MPI.MAX, root=0)
sum_global = comm.reduce(avg_local * len(sub_arreglo), op=MPI.SUM, root=0)
count_global = comm.reduce(len(sub_arreglo), op=MPI.SUM, root=0)

# Paso 6: Imprimir resultados solo en el root
if rank == 0:
    avg_global = sum_global / count_global
    print("\n===== Estadísticas Globales =====")
    print(f"Valor mínimo global: {min_global:.4f}")
    print(f"Valor máximo global: {max_global:.4f}")
    print(f"Promedio global: {avg_global:.4f}")

