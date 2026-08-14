
import sys
from pathlib import Path
import ast 

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt



# Constants


LEARNING_RATE = 0.1
EPOCHS = 500



# Helper Functions


def sigmoid(z):
    """Sigmoid activation."""
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))


def add_bias(x):
    """Add a column of ones."""
    return np.hstack(
        (np.ones((len(x), 1)), x)
    )


def binary_cross_entropy(y, prediction):
    """Binary cross entropy loss."""

    prediction = np.clip(
        prediction,
        1e-12,
        1 - 1e-12
    )

    return -np.mean(
        np.sum(
            y * np.log(prediction)
            + (1-y) * np.log(1-prediction),
            axis=1
        )
    )



# Neural Network


class NeuralNetwork:

    def __init__(
        self,
        layers,
        alpha=LEARNING_RATE,
        lam=0.0,
        seed=42
    ):

        self.layers = layers
        self.alpha = alpha
        self.lam = lam

        rng = np.random.default_rng(seed)

        self.theta = []

        # Randomly initialize each weight matrix.
        for n_input, n_output in zip(
            layers[:-1],
            layers[1:]
        ):
            print(n_input)
            print(n_output)

            limit = np.sqrt(6 / (n_input + n_output))

            weights = rng.uniform(
                -limit,
                limit,
                (n_output, n_input + 1)
            )

            self.theta.append(weights)


    def set_weights(self, weights):
        """Used for the backpropagation examples."""

        self.theta = [
            np.array(w, dtype=float)
            for w in weights
        ]



    def forward(self, x):

        activations = [x]

        biased = []

        z_values = []

        current = x

        for weights in self.theta:

            current_bias = add_bias(current)

            z = current_bias @ weights.T

            current = sigmoid(z)

            biased.append(current_bias)

            z_values.append(z)

            activations.append(current)

        return (
            current,
            activations,
            biased,
            z_values
        )


   # calcuate cost 

    def cost(self, x, y):

        prediction = self.forward(x)[0]

        regularization = 0

        for weights in self.theta:

            regularization += np.sum(
                weights[:,1:]**2
            )

        return (
            binary_cross_entropy(
                y,
                prediction
            )
            +
            self.lam * regularization
            /
            (2 * len(x))
        )


    # calcaute gradients

    def gradients(self, x, y):

        prediction, activations, biased, _ = self.forward(x)

        m = len(x)

        deltas = [None] * len(self.theta)

        # Output layer

        deltas[-1] = prediction - y


        # Hidden layers

        for layer in range(
            len(self.theta)-2,
            -1,
            -1
        ):

            error = (
                deltas[layer+1]
                @
                self.theta[layer+1][:,1:]
            )

            activation = activations[layer+1]

            deltas[layer] = (
                error
                *
                activation
                *
                (1-activation)
            )


        gradients = []

        for layer, delta in enumerate(deltas):

            gradient = (
                delta.T
                @
                biased[layer]
            ) / m


            # L2 Regularization
            gradient[:,1:] += (
                self.lam
                *
                self.theta[layer][:,1:]
                /
                m
            )

            gradients.append(gradient)

        return gradients


    # traning helper

    def train(self, x, y):

        history = []

        for epoch in range(EPOCHS):

            gradients = self.gradients(
                x,
                y
            )

            for layer in range(len(self.theta)):

                self.theta[layer] -= (
                    self.alpha
                    *
                    gradients[layer]
                )

            history.append(
                self.cost(x, y)
            )

            if epoch % 100 == 0:
                print(epoch, self.cost(x, y))

        return history


    # preditions

    def predict(self, x):

        prediction = self.forward(x)[0]

        return (
            prediction >= 0.5
        ).astype(int)
    

# Data Processing


def load_data(filename, label_column, positive_label, drop_columns=None):
    """
    Read CSV and prepare X and y.
    """

    df = pd.read_csv(filename)

    # Remove empty columns
    df = df.dropna(axis=1, how="all")

    # Remove ID column if needed
    if drop_columns:
        df = df.drop(columns=drop_columns, errors="ignore")

    # Labels
    labels = df[label_column].astype(str).str.strip()

    # Features
    features = df.drop(columns=[label_column])

    # Convert categorical variables
    features = pd.get_dummies(features)

    # Convert everything to numeric
    features = features.apply(pd.to_numeric, errors="coerce")

    # Fill missing values
    features = features.fillna(features.mean())

    X = features.to_numpy(dtype=float)

    y = (
        labels.str.lower()
        ==
        positive_label.lower()
    ).astype(float)

    y = y.to_numpy().reshape(-1,1)

    return X, y




def normalize(train, test):

    mean = train.mean(axis=0)

    std = train.std(axis=0)

    std[std==0] = 1

    train = (train-mean)/std

    test = (test-mean)/std

    return train, test




def create_folds(y):

    rng = np.random.default_rng(42)

    folds = [[] for _ in range(10)]

    for value in np.unique(y):

        indexes = np.where(
            y.reshape(-1)==value
        )[0]

        rng.shuffle(indexes)

        parts = np.array_split(indexes,10)

        for i in range(10):

            folds[i].extend(parts[i])

    return [
        np.array(fold)
        for fold in folds
    ]




def metrics(y, prediction):

    y = y.reshape(-1)

    prediction = prediction.reshape(-1)

    tp = np.sum(
        (y==1) &
        (prediction==1)
    )

    tn = np.sum(
        (y==0) &
        (prediction==0)
    )

    fp = np.sum(
        (y==0) &
        (prediction==1)
    )

    fn = np.sum(
        (y==1) &
        (prediction==0)
    )

    accuracy = (tp+tn)/len(y)

    precision = tp/(tp+fp) if tp+fp else 0

    recall = tp/(tp+fn) if tp+fn else 0

    f1 = (
        2*precision*recall/
        (precision+recall)
        if precision+recall
        else 0
    )

    return accuracy, precision, recall, f1



# cross validation
def cross_validation(X, y, hidden_layers, lam):

    folds = create_folds(y)

    all_indexes = np.arange(len(X))

    stored_accuracy = []

    stored_precision = []

    stored_recall = []

    stored_f1 = []

    for test_indexes in folds:

        train_indexes = np.setdiff1d(
            all_indexes,
            test_indexes
        )

        X_train = X[train_indexes]

        X_test = X[test_indexes]

        y_train = y[train_indexes]

        y_test = y[test_indexes]

        X_train, X_test = normalize(
            X_train,
            X_test
        )

        model = NeuralNetwork(

            [X.shape[1]]
            +
            hidden_layers
            +
            [1],

            alpha=LEARNING_RATE,

            lam=lam

        )

        model.train(
            X_train,
            y_train
        )

        prediction = model.predict(
            X_test
        )

        accuracy, precision, recall, f1 = metrics(
            y_test,
            prediction
        )

        stored_accuracy.append(accuracy)

        stored_precision.append(precision)

        stored_recall.append(recall)

        stored_f1.append(f1)

    return (

        np.mean(stored_accuracy),

        np.mean(stored_precision),

        np.mean(stored_recall),

        np.mean(stored_f1)

    )




def run_experiments(X, y, filename, ARCHITECTURES, Lambdas):

    filename= filename.split(".")[0]

    rows = []

    LAMBDAS = Lambdas
   
    for architecture in ARCHITECTURES:

        for lam in LAMBDAS:

            print(
                "Architecture:",
                architecture,
                " Lambda:",
                lam
            )

            accuracy, precision, recall, f1 = cross_validation(

                X,

                y,

                architecture,

                lam

            )

            rows.append({

                "Architecture":
                    architecture,

                "Lambda":
                    lam,

                "Accuracy":
                    accuracy,

                "Precision":
                    precision,

                "Recall":
                    recall,

                "F1":
                    f1

            })

    results = pd.DataFrame(rows)

    print()

    print(results)

    results.to_csv(
        f"results_{filename}.csv",
        index=False
    )

    return results


# Learning Curve


def learning_curve(X, y, filename, hidden=None, size= None, lamb=None ):

    filename=filename.split('.')[0]

    rng = np.random.default_rng(42)

    indexes = np.arange(len(X))
    rng.shuffle(indexes)

    split = int(len(X) * 0.8)

    train_indexes = indexes[:split]
    test_indexes = indexes[split:]

    X_train = X[train_indexes]
    y_train = y[train_indexes]

    X_test = X[test_indexes]
    y_test = y[test_indexes]

    X_train, X_test = normalize(X_train, X_test)
    sizes = []


    if size == None :
    
        #for s in [0,5,10,20,30,40,50,60,70,80,90,100,110,120,130,140,150,160,170,180,190,200,200,210,220,230,240,250,260,270,280,290,300,310,320,330,340,350,360,370,380,390,400,len(X_train)]:

           # if s <= len(X_train):
           #     sizes.append(s)
        sizes = np.linspace(
            20,
            len(X_train),
            30,
            dtype=int
        )

        sizes = np.concatenate(
            ([5, 10], sizes)
        )

        sizes = np.unique(sizes)
    else:
        sizes.append(size)

    train_costs = []
    test_costs = []

    if  hidden ==None:
        hidden = [8,4]
    else:
        hidden = hidden

    for size in sizes:
        
        if lamb != None:
            model = NeuralNetwork(
                [X.shape[1]] + hidden + [1],
                lam=lamb
            )
        else:
             model = NeuralNetwork(
                [X.shape[1]] + hidden + [1],
                lam=0.01
            )

        model.train(
            X_train[:size],
            y_train[:size]
        )

        train_costs.append(
            model.cost(
                X_train[:size],
                y_train[:size]
            )
        )
        
        test_prediction = model.forward(X_test)[0]

        test_J = binary_cross_entropy(
            y_test,
            test_prediction
        )

        test_costs.append(test_J)
        if size == 5 or size == 10:
            print(
                "Training samples:",
                size,
                "Test J:",
                test_J
            )

    plt.figure(figsize=(7,5))

    plt.plot(
        sizes,
        test_costs,
        marker="o",
        label="Test Cost"
    )

    plt.xlabel("Number of Training Samples")
    plt.ylabel("Test Performance J")
    plt.title("Learning Curve")
    plt.grid(True)
    
    plt.tight_layout()

    plt.savefig(
        f"learning_curve_{filename}.png"
    )

    plt.close()



# Backpropagation Verification


def print_matrix(values):
    print(
        np.array2string(
            np.asarray(values),
            precision=5,
            floatmode="fixed"
        )
    )


def verify_case(name, layers, weights, X, y, lam):

    model = NeuralNetwork(
        layers,
        lam=lam
    )

    # Use the weights from the instructor example
    model.set_weights(weights)

    X = np.array(X, dtype=float)
    y = np.array(y, dtype=float)

  
    # Forward propagation
  

    prediction, activations, biased, z_values = model.forward(X)

    m = len(X)

  
    # Backpropagation
  

    deltas = [None] * len(model.theta)

    # Output layer
    deltas[-1] = prediction - y

    # Hidden layers
    for layer in range(
        len(model.theta) - 2,
        -1,
        -1
    ):

        error = (
            deltas[layer + 1]
            @ model.theta[layer + 1][:, 1:]
        )

        activation = activations[layer + 1]

        deltas[layer] = (
            error
            * activation
            * (1 - activation)
        )

  
    # Gradient for every individual training example
  

    instance_gradients = []

    for layer in range(len(model.theta)):

        gradient = np.einsum(
            "mi,mj->mij",
            deltas[layer],
            biased[layer]
        )

        instance_gradients.append(gradient)

  
    # Average and regularized gradients
  

    raw_gradients = []
    final_gradients = []

    for layer in range(len(model.theta)):

        raw = (
            deltas[layer].T
            @ biased[layer]
        ) / m

        final = raw.copy()

        # L2 regularization
        # Do not regularize bias weight
        final[:, 1:] += (
            lam
            * model.theta[layer][:, 1:]
            / m
        )

        raw_gradients.append(raw)
        final_gradients.append(final)

  
    # Individual costs
  

    clipped = np.clip(
        prediction,
        1e-12,
        1 - 1e-12
    )

    instance_costs = -np.sum(
        y * np.log(clipped)
        +
        (1-y) * np.log(1-clipped),
        axis=1
    )

  
    # Print network information
  

    print()
    print("=" * 70)
    print(name)
    print("=" * 70)

    print("Architecture:", layers)
    print("Lambda:", lam)

    for layer, theta in enumerate(
        model.theta,
        start=1
    ):

        print()
        print(f"Theta{layer}:")

        print_matrix(theta)

  
    # Print each training example
  

    for i in range(m):

        print()
        print("-" * 70)
        print("Training instance", i + 1)
        print("-" * 70)

        print("Input:")
        print_matrix(X[i:i+1])

        print("Expected output:")
        print_matrix(y[i:i+1])

        print("Input activation including bias:")
        print_matrix(
            biased[0][i:i+1]
        )

        # z and activation values
        for layer in range(len(z_values)):

            print()

            print(
                f"z layer {layer + 2}:"
            )

            print_matrix(
                z_values[layer][i:i+1]
            )

            print(
                f"activation layer {layer + 2}:"
            )

            print_matrix(
                activations[layer + 1][i:i+1]
            )

        print()
        print("Prediction:")
        print_matrix(
            prediction[i:i+1]
        )

        print(
            "Cost J:",
            round(instance_costs[i], 5)
        )

        # Delta values
        print()

        for layer in range(len(deltas)):

            print(
                f"Delta layer {layer + 2}:"
            )

            print_matrix(
                deltas[layer][i:i+1]
            )

        # Individual gradients
        print()

        for layer in range(
            len(instance_gradients)
        ):

            print(
                f"Gradient Theta{layer + 1}:"
            )

            print_matrix(
                instance_gradients[layer][i]
            )

  
    # Final results
  

    print()
    print("=" * 70)

    print(
        "Final regularized cost J:",
        round(model.cost(X, y), 5)
    )

    print()

    for layer in range(len(raw_gradients)):

        print(
            f"Average gradient Theta{layer + 1}:"
        )

        print_matrix(
            raw_gradients[layer]
        )

    print()

    for layer in range(len(final_gradients)):

        print(
            f"Final regularized gradient Theta{layer + 1}:"
        )

        print_matrix(
            final_gradients[layer]
        )



# Backpropagation Example 1


def verify_example1():

    verify_case(
        "Backpropagation Example 1",

        [1, 2, 1],

        [
            [
                [0.4, 0.1],
                [0.3, 0.2]
            ],

            [
                [0.7, 0.5, 0.6]
            ]
        ],

        [
            [0.13],
            [0.42]
        ],

        [
            [0.90],
            [0.23]
        ],

        0.0
    )



# Backpropagation Example 2


def verify_example2():

    verify_case(
        "Backpropagation Example 2",

        [2, 4, 3, 2],

        [
            [
                [0.42, 0.15, 0.40],
                [0.72, 0.10, 0.54],
                [0.01, 0.19, 0.42],
                [0.30, 0.35, 0.68]
            ],

            [
                [0.21, 0.67, 0.14, 0.96, 0.87],
                [0.87, 0.42, 0.20, 0.32, 0.89],
                [0.03, 0.56, 0.80, 0.69, 0.09]
            ],

            [
                [0.04, 0.87, 0.42, 0.53],
                [0.17, 0.10, 0.95, 0.69]
            ]
        ],

        [
            [0.32, 0.68],
            [0.83, 0.02]
        ],

        [
            [0.75, 0.98],
            [0.75, 0.28]
        ],

        0.25
    )


def verify_examples(filename):

    if "example1" in filename.lower():

        verify_example1()

    elif "example2" in filename.lower():

        verify_example2()

    else:

        print(
            "Unknown backpropagation example."
        )



# Main


def main():

    if len(sys.argv) < 2:

        print()
        print("Usage:")
        print("python3 nn.py wdbc.csv")
        print("python3 nn.py loan.csv")
        print("python3 nn.py backprop_example1.txt")
        print("python3 nn.py backprop_example2.txt")
        return


    filename = sys.argv[1]

    


  
    # Backpropagation examples
  

    if filename.endswith(".txt"):

        verify_examples(filename)

        return
    
    if len(sys.argv)>2 and sys.argv[2] != None:

        learning_curve_argv =sys.argv[2]
        if learning_curve_argv =="l":
            if sys.argv[4]!= None:
                LAMBDAS= [float(sys.argv[4])]
            else:
                LAMBDAS=[0.0,1.0,2.0,3.0,4.0,5.0,6.0,7.0,8.0,9.0,10]
            if sys.argv[3]!= None:
                ARCHITECTURES=[]
                ARCHITECTURES=[ast.literal_eval(sys.argv[3])]
                hidden=ARCHITECTURES[0]
            else:
                ARCHITECTURES= [[2],
                                [3],
                                [4],
                                [5],
                                [6],
                                [7],
                                [8],
                                [9],
                                [10],
                                [11],
                                [12],
                                [13],
                                [14],
                                [15],
                                [16],
                                [17],
                                [18],
                                [19],
                                [20]]
    else:
        ARCHITECTURES= [[2],
                        [3],
                        [4],
                        [5],
                        [6],
                        [7],
                        [8],
                        [9],
                        [10],
                        [11],
                        [12],
                        [13],
                        [14],
                        [15],
                        [16],
                        [17],
                        [18],
                        [19],
                        [20],           
                        ]
        LAMBDAS=[0.0,1.0,2.0,3.0,4.0,5.0,6.0,7.0,8.0,9.0,10]
        hidden=[8,4]



  
    # WDBC
  

    if "rice" in filename.lower():

        print("Running WDBC dataset...")

        X, y = load_data(

            filename,

            label_column="label",

            positive_label="1"
        )


  
    # Loan
  

    elif "parkinsons" in filename.lower():

        print("Running Loan dataset...")

        X, y = load_data(

            filename,

            label_column="Diagnosis",

            positive_label="1"

        )
    
    elif "credit_approval" in filename.lower():

        print("Running Loan dataset...")

        X, y = load_data(

            filename,

            label_column="label",

            positive_label="1"

        )

    elif "digits" in filename.lower():

        print("Running Loan dataset...")

        X, y = load_data(

            filename,

            label_column="label",

            positive_label="1"

        )
    
    elif "iris" in filename.lower():

        print("Running Loan dataset...")

        X, y = load_data(

            filename,

            label_column="Species",

            positive_label="1"

        )
    
    elif "banknote_auth" in filename.lower():

        print("Running Loan dataset...")

        X, y = load_data(

            filename,

            label_column="label",

            positive_label="1"

        )

    else:

        print("Unknown dataset.")

        return
    
    
    print("Unique labels:", np.unique(y, return_counts=True))


    print()

    print("Running experiments...")

    run_experiments(X, y, filename, ARCHITECTURES, LAMBDAS)

    print()

    print("Generating learning curve...")

    if len(sys.argv)>2:

        learning_curve(X, y,filename, hidden=hidden, size=None, lamb=LAMBDAS[0])

    else:
        pass
        

    print()

    print("Finished!")

    print("Results saved to results.csv")
    print("Learning curve saved to learning_curve.png")




if __name__ == "__main__":
 #calling the main function 
    main()

