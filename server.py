from modules import network
import numpy as np
import pickle
import socket
import struct



with open('D:/Dev/Code/Python/Practice/NeuralNetworks/NeuralNetworks/Networks/network_2.pkl', 'rb') as f:
    net = pickle.load(f)

print("Network loaded from network_2.pkl")

HOST, PORT = '127.0.0.1', 5000
server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server.bind((HOST, PORT))
server.listen(1)


while True:
    conn, addr = server.accept()
    print(f"Connected by {addr}")

    expected_bytes = 784 * 4
    data = b""
    while len(data) < expected_bytes:
        packet = conn.recv(4096)
        if not packet: break
        data += packet

    floats = struct.unpack('<784f', data)
    x = np.array(floats).reshape(784, 1)

    output = net.feedforward(x)
    prediction = int(np.argmax(output))

    conn.sendall(str(prediction).encode('utf-8'))
    conn.close()


