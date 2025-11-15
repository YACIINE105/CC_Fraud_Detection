import pandas as pd
from collections import Counter
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import SMOTE
import numpy as np

def over_sample(X, y):
    counter = Counter(y)
    mijority_class = max(counter, key= counter.get)
    minority_class = min(counter, key= counter.get)

    new_minority_size = int(counter[mijority_class])//2    # divide the size of the minority class by 2

    sampling_stratgey = {minority_class: new_minority_size}

    over = SMOTE(random_state=1, sampling_strategy=sampling_stratgey, k_neighbors=3)
    X_os, y_os = over.fit_resample(X, y)
    counter = Counter(y_os)
    print("Resampled dataset shape %s" % counter)
    return X_os, y_os



def under_sample(X, y):
    counter = Counter(y)
    mijority_class = max(counter, key= counter.get)
    minority_class = min(counter, key= counter.get)

    new_mijority_size = int(counter[minority_class])*200    # x10 the size of the minority class  305* 100 = 30500

    sampling_stratgey = {mijority_class: new_mijority_size} 

    under = RandomUnderSampler(random_state=1, sampling_strategy=sampling_stratgey)
    X_us, y_us = under.fit_resample(X, y)
    counter = Counter(y_us)
    print("Resampled dataset shape %s" % counter)
    return X_us, y_us



def under_over_sample(X, y):
    # Count the distribution of classes
    counter = Counter(y)
    print("Original dataset shape %s" % counter)

    # Dynamically find the majority and minority class labels
    # min(counter, key=counter.get) finds the key with the smallest value
    minority_class = min(counter, key=counter.get)
    majority_class = max(counter, key=counter.get)

    # Set the desired ratio. Here, we want the majority class to be
    # twice the size of the minority class.
    new_majority_size = int(counter[majority_class])//2

    # Define the sampling strategy for the MAJORITY class
    # The key is the class label to change, the value is its new size.
    sampling_strategy = {majority_class: new_majority_size}

    # Create and apply the sampler
    rus = RandomUnderSampler(sampling_strategy=sampling_strategy, random_state=42)
    # i try to use SMOTE and i should try using different K_neighbors start with 5 , 4, 3
    over_sampling = SMOTE(random_state=1, sampling_strategy={minority_class: new_majority_size}, k_neighbors=5)
    from imblearn.pipeline import Pipeline as imb_Pipeline
    pipe= imb_Pipeline(steps=[('o', over_sampling), ('u', rus)])
    X_us, y_us = pipe.fit_resample(X, y)
    counter = Counter(y_us)
    print("Resampled dataset shape %s" % Counter(y_us))
    print("minority_class:", minority_class)
    print("majority_class:", majority_class)
    print(counter)
    return X_us, y_us


 
if __name__ == '__main__':

    data = np.loadtxt('train.csv', delimiter=',', skiprows=1)
    X= data[:, :-1]
    y = data[:, -1]
    X_us, y_us = under_sample(X, y)
