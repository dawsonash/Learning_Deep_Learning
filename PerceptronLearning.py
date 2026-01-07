import random
import matplotlib.pyplot as plt
import numpy as np

color_list = ['r-', 'm-', 'y-', 'c-', 'b-', 'g-']
color_index = 0


#First element in vector x must be 1
#Length of w and x must be n+1 for neuron with n inputs
#def compute_output(w,x):
#    z=0.0
#    for i in range(len(w)):
#        z+= x[i] * w[i] #compute sum of weighted inputs
#    if z < 0: # apply sign function
#        return -1
#    else:
#        return 1

    
def compute_vector_output(w,x):
    z = np.dot(w,x)
    return np.sign(z)



def show_learning(w):
    global color_index
    print ('w0 =', '%5.2f' % w[0], ', w1 =', '%5.2f' % w[1], ', w2 =', '%5.2f' % w[2])

    if color_index == 0:
        plt.plot([1.0], [1.0], 'b_', markersize = 12)
        plt.plot([-1.0, 1.0, -1.0], [1.0, -1.0, -1.0], 'r+', markersize = 12)
        plt.axis([-2, 2, -2, 1])
        plt.xlabel('x1')
        plt.ylabel('x2')
    x = [-2.0, 2.0]
    if abs(w[2]) < 1e-5:
        y = [-w[1]/(1e-5)*(-2.0)+(-w[0]/(1e-5)), -w[1]/(1e-5)*(2.0)+(-w[0]/(1e-5))]
    else:
        y = [-w[1]/w[2]*(-2.0)+(-w[0]/w[2]), -w[1]/w[2]*(2.0)+(-w[0]/w[2])]
    plt.plot(x, y, color_list[color_index])
    if color_index < (len(color_list) - 1):
        color_index += 1

    #Define variables needed to make control training process.
random.seed(7)
learning_rate = 0.1
index_list = [0,1,2,3]

x_train = [(1.0, -1.0, -1.0), (1.0, -1.0, 1.0), (1.0, 1.0, -1.0), (1.0, 1.0, 1.0)]
y_train = [1.0, 1.0, 1.0, -1.0]

w = [0.2, -0.6, 0.25]

show_learning(w)


all_correct = False
while not all_correct:
    all_correct = True
    random.shuffle(index_list)
    for i in index_list:
        x = x_train[i]
        y = y_train[i]
        p_out = compute_vector_output(w,x)
        if y != p_out:
            for j in range(0,len(w)):
                w[j] += (y * learning_rate * x[j])
            all_correct = False
            show_learning(w)
plt.show()

