# Generalizable Device Placement

이 프로젝트는 TensorFlow에서 PyTorch로 변환된 일반화 가능한 디바이스 배치 모델입니다.

## 환경 설정

### PyTorch 환경 설치

```bash
pip install -r requirements.txt
```

### 주요 의존성

- PyTorch >= 1.9.0
- torchvision >= 0.10.0
- numpy >= 1.19.0
- networkx >= 2.5
- matplotlib >= 3.3.0
- tensorboard >= 2.4.0
- scipy >= 1.7.0

## 주요 변경사항

### TensorFlow에서 PyTorch로 변환된 주요 컴포넌트

1. **nn_primitives.py**: 신경망 기본 구성요소들을 PyTorch nn.Module로 변환
2. **simple_nn.py**: 간단한 신경망 모델을 PyTorch로 변환
3. **progressive_nn.py**: 점진적 신경망을 PyTorch로 변환
4. **mp_progressive_nn.py**: 메시지 패싱 점진적 신경망을 PyTorch로 변환
5. **rl_agent.py**: 강화학습 에이전트를 PyTorch로 변환
6. **progressive_placer.py**: 점진적 배치기를 PyTorch로 변환
7. **coord.py**: 코디네이터를 PyTorch로 변환
8. **tf_env.py**: TensorFlow 런타임을 PyTorch 런타임으로 변환

### 주요 변환 내용

- TensorFlow placeholder → PyTorch tensor
- TensorFlow Session → PyTorch model forward pass
- TensorFlow Saver → PyTorch torch.save/load
- TensorFlow SummaryWriter → PyTorch SummaryWriter
- TensorFlow variable_scope → PyTorch nn.Module
- TensorFlow gradients → PyTorch autograd

## 사용법

기존 TensorFlow 코드와 동일한 인터페이스를 유지하면서 PyTorch 백엔드를 사용합니다.

## 주의사항

- 일부 TensorFlow 특화 기능들은 PyTorch에서 다른 방식으로 구현되었습니다
- GPU 메모리 관리가 PyTorch 방식으로 변경되었습니다
- 모델 저장/로드 방식이 PyTorch 형식으로 변경되었습니다
