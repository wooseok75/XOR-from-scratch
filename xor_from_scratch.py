# XOR문제 라이브러리 없이 역전파로 풀기

def relu(x): # 렐루 함수
    return x - (x < 0) * x

def sigmoid(x): # 시그모이드 함수
    return 1/(1 + 2.71828 ** -x)

def relu_diff(x): # 렐루 미분 값
    return 1 if x >= 0 else 0

def step_function(x): # 임계치(0.5) 이상이면 1, 아니면 0 반환 함수
    return 1 if x >= 0.5 else 0

def XOR(X1, X2): # XOR 함수
    prediction = sigmoid(w31 * relu(w11 * X1 + w21 * X2 + b1) + w32 * relu(w12 * X1 + w22 * X2 + b2) + b3)
    return step_function(prediction)

# 입력, 출력
x1 = [0, 0, 1, 1]
x2 = [0, 1, 0, 1]
y = [0, 1, 1, 0]
n = len(x1)

# learning rate, epochs 설정
lr = 0.01
epochs = 10000

# 가중치 초기화 (작은 임의의 값)
w11 = 0.0032152
w12 = -0.0073214
w21 = -0.0027421
w22 = 0.0087866
w31 = 0.0068392
w32 = -0.0093213

b1, b2, b3 = 0, 0, 0

for epoch in range(epochs):
    loss = 0 # log 구현이 어려워 MSE로 대체.

    for i in range(n):
        # 각 노드의 입력과 출력
        z1 = w11 * x1[i] + w21 * x2[i] + b1
        z2 = w12 * x1[i] + w22 * x2[i] + b2
        h1 = relu(z1)
        h2 = relu(z2)
        z3 = w31 * h1 + w32 * h2 + b3
        h3 = sigmoid(z3)

        # 오차에 대한 영향력(?) 구하기
        gradient_w31 = (h3 - y[i]) * h1
        gradient_w32 = (h3 - y[i]) * h2
        gradient_b3 = (h3 - y[i])

        gradient_w12 = (h3 - y[i]) * w32 * relu_diff(z2) * x1[i]
        gradient_w22 = (h3 - y[i]) * w32 * relu_diff(z2) * x2[i]
        gradient_b2 = (h3 - y[i]) * w32 * relu_diff(z2)

        gradient_w11 = (h3 - y[i]) * w31 * relu_diff(z1) * x1[i]
        gradient_w21 = (h3 - y[i]) * w31 * relu_diff(z1) * x2[i]
        gradient_b1 = (h3 - y[i]) * w31 * relu_diff(z1)

        # 가중치 조정
        w31 -= gradient_w31 * lr
        w32 -= gradient_w32 * lr
        b3 -= gradient_b3 * lr

        w12 -= gradient_w12 * lr
        w22 -= gradient_w22 * lr
        b2 -= gradient_b2 * lr

        w11 -= gradient_w11 * lr
        w21 -= gradient_w21 * lr
        b1 -= gradient_b1 * lr

        loss += (y[i] - h3) ** 2
    loss /= n

    if epoch % 1000 == 0:
        print(f"{epoch}번 째 epoch: MSE는 {loss:.5f}입니다.")
print(f"10000번 째 epoch: MSE는 {loss:.5f}입니다.")

# 결과 출력
print(f"==============결과==============")
print(f"입력값(0, 0) -> 출력: {XOR(0, 0)}")
print(f"입력값(0, 1) -> 출력: {XOR(0, 1)}")
print(f"입력값(1, 0) -> 출력: {XOR(1, 0)}")
print(f"입력값(1, 1) -> 출력: {XOR(1, 1)}")