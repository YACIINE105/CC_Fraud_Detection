import numpy as np
from credit_fraud_train import load_data

print(np.shape(load_data('val.csv')[0])) #(56960, 30)