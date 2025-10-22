import torch
from torch import *

def create_feature_matrix(n, d):
    feature_matrix = []
    instances = torch.ones(n)
    instances = instances.unsqueeze(1)
    for ins in instances:
        features = (-1-1) * torch.rand(d-1) + 1
        feat = torch.cat([ins, features], dim=0)
        feature_matrix.append(feat)
    return torch.stack(feature_matrix)
x = create_feature_matrix(3,5)
print(x)

def create_gold_parameter_vector(x, k):
    """
        x: a feature matrix, in the format returned by create_feature_matrix
        k: range of values we would like the parameter vector to take
        Returns a vector of length of its dimension (expressed as a torch.tensor) where every element is drawn uniformily
        at random between -k and k"""
    parameters = (-k-k) * torch.rand(x.size(1)) + k
    return parameters

theta = create_gold_parameter_vector(x, 10)
print("paramenter: ", theta)

def create_ideal_response_vector(x, theta, sigma_noise):
    """
    Args:
        x (a feature_matrix, in the format returned by create_feature_matrix)
        theta (tensor): a parameter vector
        sigma_noise: the standard deviation of the zero-mean normal distribution used to generate the noise
    Returns:
        A vector of length N (torch.tensor) where the nth element is theta * x^(n) + sigma_noise^(n)
        i.e. the dot product of theta and the nth row of x, plus a random draw from a zero-mean normal with standard deviation sigma_noise
    """
    
    random_draw = torch.normal(0, sigma_noise, size=list(x.shape))
    new_tensor = torch.mm(theta, x)
    return new_tensor + random_draw

print(create_ideal_response_vector(x, theta, sigma_noise=0.1))

# example = tensor([[4, 5, 6, 7, 8],
#                  [ 8.9923, -1.7138, -5.1067,  8.5076, -9.2846]])

# print(example.size(1))