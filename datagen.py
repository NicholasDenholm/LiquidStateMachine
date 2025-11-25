import numpy as np

def make_spiral(n=200):
    X = []
    Y = []
    for i in range(n):
        r = i / n * 5
        t = i / n * 4 * np.pi
        x = r * np.cos(t)
        y = r * np.sin(t)
        X.append([x, y])
        Y.append(1)

        x = r * np.cos(t + np.pi)
        y = r * np.sin(t + np.pi)
        X.append([x, y])
        Y.append(-1)

    return np.array(X), np.array(Y)

X, Y = make_spiral()


def make_moons(n=200):
    X = []
    Y = []
    for i in range(n):
        angle = np.random.rand() * np.pi
        x = np.cos(angle) + np.random.randn()*0.1
        y = np.sin(angle) + np.random.randn()*0.1
        X.append([x, y])
        Y.append(1)

        x = 1 - np.cos(angle) + np.random.randn()*0.1
        y = -np.sin(angle) + np.random.randn()*0.1 + 0.5
        X.append([x, y])
        Y.append(-1)

    return np.array(X), np.array(Y)

X, Y = make_moons()

def make_circles(n=200, r1=1, r2=3):
    X = []
    Y = []
    for i in range(n):
        angle = np.random.rand() * 2 * np.pi
        
        x = r1 * np.cos(angle) + np.random.randn()*0.1
        y = r1 * np.sin(angle) + np.random.randn()*0.1
        X.append([x, y])
        Y.append(1)

        x = r2 * np.cos(angle) + np.random.randn()*0.1
        y = r2 * np.sin(angle) + np.random.randn()*0.1
        X.append([x, y])
        Y.append(-1)

    return np.array(X), np.array(Y)

X, Y = make_circles()

def make_blobs(n=100):
    c1 = np.random.randn(n, 2) + np.array([2, 2])
    c2 = np.random.randn(n, 2) + np.array([-2, -2])
    X = np.vstack((c1, c2))
    Y = np.array([1]*n + [-1]*n)
    return X, Y

X, Y = make_blobs()

def make_wedges(n=200):
    X = []
    Y = []
    for _ in range(n):
        r = np.random.rand() * 4
        angle = np.random.rand() * np.pi

        # class +1: top-right wedge
        x = r * np.cos(angle)
        y = r * np.sin(angle)
        X.append([x, y])
        Y.append(1)

        # class -1: bottom-left wedge
        x = r * np.cos(angle + np.pi)
        y = r * np.sin(angle + np.pi)
        X.append([x, y])
        Y.append(-1)

    return np.array(X), np.array(Y)

X, Y = make_wedges()
