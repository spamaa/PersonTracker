```mermaid
---
config:
  flowchart:
    curve:  monotoneY
    nodeSpacing: 60
    rankSpacing: 65
---
flowchart TD
    EXE["&nbsp;&nbsp;&nbsp;PersonTracker.exe<br/>main.cpp&nbsp;&nbsp;&nbsp;"]
    DET["&nbsp;PersonTracker.Detection&nbsp;"]
    TRK["&nbsp;PersonTracker.Tracking&nbsp;"]
    PLT["&nbsp;PersonTracker.Platform&nbsp;"]
    ORT["&nbsp;&nbsp;ONNX Runtime&nbsp;&nbsp;"]
    OP["&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;OpenCV&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;"]

    %% 1. Warstwa -> 2. Warstwa
    EXE --> DET
    EXE --> TRK
    EXE --> PLT

    %% Połączenie poziome na 2. warstwie
    DET -.->|"Detection type"| TRK

    %% 2. Warstwa -> 3. Warstwa
    DET ---> ORT
    DET ---> OP
    PLT ---> OP

```