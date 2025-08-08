# PrimeGo AI System Design Document

## Executive Summary

A complete AlphaZero/KataGo-style training and deployment system for PrimeGo (101-point torus Go variant), including distributed self-play, continuous training pipeline, rating system, and web-based interface for human play and model battles.

See prime-go-rules.md to see what PrimeGo is.

---

## 1. System Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                     PrimeGo AI System                       │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐       │
│  │  Self-Play   │  │   Training   │  │  Gatekeeper  │       │
│  │   Workers    │→ │   Pipeline   │→ │  Evaluation  │       │
│  └──────────────┘  └──────────────┘  └──────────────┘       │
│         ↓                  ↓                  ↓             │
│  ┌──────────────────────────────────────────────────┐       │
│  │            Distributed Game Buffer               │       │
│  └──────────────────────────────────────────────────┘       │
│                           ↓                                 │
│  ┌──────────────────────────────────────────────────┐       │
│  │              Model Repository & Versioning       │       │
│  └──────────────────────────────────────────────────┘       │
│                           ↓                                 │
│  ┌──────────────────────────────────────────────────┐       │
│  │         Web Interface & API Server               │       │
│  └──────────────────────────────────────────────────┘       │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

---

## 2. Core Components

### 2.1 Game Engine

**Requirements:**
- Implement complete PrimeGo rules with modular arithmetic
- Support for fast batch position evaluation
- Zobrist hashing for position caching
- Move generation with legal move filtering

**Key Classes:**

```python
class PrimeGoEngine:
    - board_state: np.ndarray[101]  # 0=empty, 1=black, 2=white
    - ko_point: int
    - move_history: List[int]
    - captured_count: Dict[int, int]

    methods:
    - make_move(move: int) -> bool
    - get_legal_moves() -> List[int]
    - is_terminal() -> bool
    - get_score() -> float
    - get_canonical_hash() -> int
```

### 2.2 Neural Network Architecture

**Network Design:**

```python
PrimeGoNet:
  Input: [batch_size, 32, 101]  # 32 feature planes
  
  # Encoder blocks (20 residual blocks)
  ResBlock_1..20:
    - Conv1d(channels=256, kernel=3, padding=circular)
    - BatchNorm + ReLU
    - Conv1d(channels=256, kernel=3, padding=circular)
    - BatchNorm + Skip connection + ReLU
  
  # Multiple heads for different outputs
  PolicyHead:
    - Conv1d(256→32, kernel=1)
    - Flatten → Linear(32*101→102)  # 101 moves + pass
    
  ValueHead:
    - Conv1d(256→16, kernel=1)
    - GlobalPooling → Linear(16→256→3)  # win/draw/loss
    
  OwnershipHead:
    - Conv1d(256→1, kernel=1)  # per-point ownership
    
  ScoreHead:
    - GlobalPooling → Linear(256→128→1)  # final score
```

**Input Features (32 planes):**
1. Current player stones (1 plane)
2. Opponent stones (1 plane)
3. Empty points (1 plane)
4. Turns since each point was played (1 plane)
5. Liberty counts 1,2,3,4+ (4 planes)
6. Capture size would be 1,2,3,4+ (4 planes)
7. Self-atari size (1 plane)
8. Liberties after move (1 plane)
9. Ko points (1 plane)
10. Valid moves (1 plane)
11-26. Last 8 board positions for each player (16 planes)

### 2.3 MCTS with Neural Guidance

**Algorithm Enhancements:**

```python
class PrimeGoMCTS:
    config:
      - simulations_per_move: 800-1600
      - cpuct: 1.5
      - virtual_loss: 3
      - root_dirichlet_alpha: 0.03
      - root_exploration_fraction: 0.25
      
    features:
      - Parallel tree search with virtual losses
      - Progressive widening for large action spaces
      - Transposition table with DAG support
      - Time management system
      - Pondering during opponent's turn
```

### 2.4 Self-Play System

**Distributed Architecture:**

```python
class SelfPlayCoordinator:
    components:
      - GameGenerator: Manages game generation tasks
      - WorkerPool: Distributed worker management
      - BufferManager: Circular buffer of games
      - CheckpointManager: Model version control
    
    config:
      - games_per_generation: 25,000
      - worker_count: 100
      - games_per_worker_batch: 8
      - position_shuffle_buffer: 500,000
      - temperature_schedule:
          moves_0_30: temp=1.0
          moves_30+: temp→0
      - resignation_threshold: -0.95
      - komi_randomization: [-3, 3]
```

**Worker Design:**

```python
class SelfPlayWorker:
    initialization:
      - Load latest model checkpoint
      - Initialize MCTS tree
      - Connect to coordinator
    
    game_loop:
      1. Request game parameters from coordinator
      2. Play complete game with MCTS
      3. Add Dirichlet noise at root
      4. Apply temperature to move selection
      5. Record (state, policy, value) tuples
      6. Upload game record to buffer
      7. Periodically update model
```

### 2.5 Training Pipeline

**Continuous Training Loop:**

```python
class TrainingPipeline:
    stages:
      1. Data Collection:
         - Sample minibatch from position buffer
         - Apply symmetry augmentations
         - Balance by game phase (opening/middle/endgame)
      
      2. Training Step:
         - Forward pass through network
         - Multi-task loss:
           L = λ₁L_policy + λ₂L_value + λ₃L_ownership + λ₄L_score
         - Gradient accumulation for large batches
         - Mixed precision training (FP16)
      
      3. Learning Rate Schedule:
         - Warmup: 0 → peak over 1000 steps
         - Cosine annealing with restarts
         - Peak LR: 0.02
         - Min LR: 0.0001
      
      4. Regularization:
         - L2 weight decay: 0.0001
         - Dropout in value head: 0.3
         - Stochastic depth in residual blocks
```

**Training Configuration:**

```yaml
training:
  batch_size: 1024
  accumulation_steps: 4  # Effective batch: 4096
  checkpoint_interval: 1000
  validation_interval: 100
  epochs_per_generation: 1
  optimizer: AdamW
  gradient_clip: 1.0
  
data:
  window_size: 2,000,000  # positions
  sample_reuse: 4  # times each position is sampled
  augmentation_symmetries: 8  # rotations on torus
```

### 2.6 Gatekeeper & Evaluation

**Model Evaluation System:**

```python
class GatekeeperEvaluator:
    evaluation_protocol:
      1. Match Settings:
         - 400 games minimum
         - Alternating colors
         - No randomization
         - Fixed 1600 simulations
      
      2. Acceptance Criteria:
         - Win rate > 55% vs current best
         - No degradation in specific positions
         - Stable performance across game phases
      
      3. Rating System:
         - Elo ratings with Bayesian updates
         - Confidence intervals
         - Head-to-head matrix
      
      4. Regression Tests:
         - Tactical test suite (100 positions)
         - Strategic benchmarks (50 positions)
         - Known optimal endgames
```

### 2.7 Model Export & Deployment

**Export Formats:**

```python
class ModelExporter:
    formats:
      1. PyTorch Native:
         - Full checkpoint with optimizer state
         - Inference-only state dict
      
      2. ONNX:
         - Optimized for web deployment
         - Quantized INT8 version
      
      3. TensorRT:
         - GPU-optimized for inference servers
      
      4. CoreML:
         - iOS/macOS deployment
      
      5. TensorFlow.js:
         - Browser-based inference
```

---

## 3. Web Interface System

### 3.1 Backend Architecture

**API Server Design:**

```python
# FastAPI-based server
class PrimeGoAPIServer:
    
    endpoints:
      # Game Management
      POST   /api/game/create
      GET    /api/game/{game_id}/state
      POST   /api/game/{game_id}/move
      DELETE /api/game/{game_id}
      
      # AI Analysis
      POST   /api/analyze/position
      GET    /api/analyze/best_moves
      POST   /api/analyze/variations
      
      # Model Management
      GET    /api/models/list
      POST   /api/models/load/{model_id}
      GET    /api/models/compare
      
      # Tournaments
      POST   /api/tournament/create
      GET    /api/tournament/{id}/status
      GET    /api/tournament/{id}/games
      
      # WebSocket for real-time
      WS     /ws/game/{game_id}
      WS     /ws/analysis
```

**Inference Server:**

```python
class InferenceServer:
    architecture:
      - Model serving: TorchServe / Triton
      - Request batching with 50ms window
      - GPU pool management
      - Cache layer for common positions
      - Horizontal scaling with load balancer
    
    performance_targets:
      - Latency: <100ms for single position
      - Throughput: 1000 positions/second
      - Concurrent games: 1000+
```

### 3.2 Frontend Design

**Technology Stack:**
- Framework: React 18 with TypeScript
- State Management: Zustand
- Board Rendering: Canvas/WebGL (Pixi.js)
- Styling: Tailwind CSS
- Real-time: Socket.io

**Core Components:**

```typescript
interface PrimeGoWebUI {
  components: {
    // Game Board
    BoardRenderer: {
      - Torus visualization with wraparound hints
      - Stone placement with legal move indicators
      - Territory ownership overlay
      - Heat map for AI analysis
      - Variation tree display
    },
    
    // Analysis Panel
    AnalysisPanel: {
      - Win rate graph
      - Best moves list with visit counts
      - Principal variation display
      - Per-move time allocation
      - Score estimation
    },
    
    // Model Battle Arena
    BattleArena: {
      - Model selection dropdowns
      - Thinking time controls
      - Game speed adjustment
      - Statistics dashboard
      - Tournament bracket display
    },
    
    // Game Controls
    GameControls: {
      - Move navigation
      - Variation branching
      - Comment system
      - SGF import/export
      - Position sharing via URL
    }
  }
}
```

**UI Mockup Structure:**

```
┌────────────────────────────────────────────────────┐
│  PrimeGo AI Arena                    [User Menu]   │
├────────────────────────────────────────────────────┤
│ ┌──────────────┐ ┌─────────────────────────────┐   │
│ │              │ │   Win Rate Graph            │   │
│ │              │ ├─────────────────────────────┤   │
│ │    Board     │ │   Best Moves:               │   │
│ │   Display    │ │   1. D5 (45.2%, 1.2k)       │   │
│ │  [WebGL]     │ │   2. K7 (44.8%, 0.9k)       │   │
│ │              │ │   3. Pass (10.0%, 0.1k)     │   │
│ │              │ ├─────────────────────────────┤   │
│ └──────────────┘ │   Analysis Output           │   │
│                  └─────────────────────────────┘   │
│ ┌───────────────────────────────────────────────┐  │
│ │ [←][→] Move 45  [Autoplay] [Download SGF]     │  │
│ └───────────────────────────────────────────────┘  │
└────────────────────────────────────────────────────┘
```

### 3.3 Features Implementation

**Human vs AI:**
```javascript
class HumanVsAI {
  features: [
    - Adjustable AI strength (via simulations)
    - Time controls (Fischer/Byo-yomi)
    - Handicap system
    - Take-back moves
    - Hints and teaching mode
    - Post-game analysis
  ]
}
```

**Model vs Model Battles:**
```javascript
class ModelBattle {
  features: [
    - Automated tournaments
    - Round-robin and knockout formats
    - Real-time spectating
    - Game broadcasting
    - Statistics and ratings
    - Opening book testing
  ]
}
```

---

## 4. Infrastructure & Deployment

### 4.1 Development Environment

```yaml
development:
  languages:
    - Python 3.10+ (training pipeline)
    - TypeScript 4.9+ (web frontend)
    - Rust (optional: game engine optimization)
  
  frameworks:
    - PyTorch 2.0+ with DDP
    - FastAPI for backend
    - React 18 for frontend
  
  tools:
    - Docker & Kubernetes
    - Weights & Biases for tracking
    - Ray for distributed computing
    - Redis for caching
    - PostgreSQL for game records
```

### 4.2 Training Infrastructure

```yaml
training_cluster:
  self_play_nodes:
    - CPU: 64 cores per node
    - RAM: 128GB
    - Count: 10-20 nodes
    - Total: 640-1280 CPU cores
  
  training_nodes:
    - GPU: 8x A100 80GB
    - CPU: 64 cores
    - RAM: 512GB
    - Count: 2-4 nodes
    - Storage: 10TB NVMe
  
  distributed_setup:
    - Framework: PyTorch DDP / Horovod
    - Orchestration: Kubernetes
    - Job scheduling: Slurm/Ray
```

### 4.3 Production Deployment

```yaml
production:
  inference_servers:
    - GPU: T4/V100 instances
    - Auto-scaling: 2-10 instances
    - Load balancer: NGINX
    - Cache: Redis cluster
  
  web_servers:
    - Framework: Next.js
    - CDN: Cloudflare
    - Database: PostgreSQL (RDS)
    - File storage: S3
  
  monitoring:
    - Metrics: Prometheus + Grafana
    - Logging: ELK stack
    - Alerts: PagerDuty
    - APM: DataDog
```

---

## 5. Implementation Roadmap

### Phase 1: Core Engine (Weeks 1-2)
- [ ] Implement PrimeGo game rules
- [ ] Create position representation
- [ ] Build move generator
- [ ] Add unit tests for all rules

### Phase 2: Neural Network (Weeks 3-4)
- [ ] Design network architecture
- [ ] Implement feature extraction
- [ ] Create training loop
- [ ] Validate on random play

### Phase 3: MCTS Integration (Weeks 5-6)
- [ ] Implement MCTS with NN
- [ ] Add parallelization
- [ ] Optimize performance
- [ ] Benchmark against random

### Phase 4: Self-Play Pipeline (Weeks 7-9)
- [ ] Build distributed workers
- [ ] Create game buffer system
- [ ] Implement training pipeline
- [ ] Add checkpointing

### Phase 5: Evaluation System (Weeks 10-11)
- [ ] Create gatekeeper evaluator
- [ ] Implement rating system
- [ ] Build regression tests
- [ ] Add model versioning

### Phase 6: Web Interface (Weeks 12-14)
- [ ] Design API endpoints
- [ ] Build React frontend
- [ ] Implement board renderer
- [ ] Add analysis features

### Phase 7: Model Battle Arena (Weeks 15-16)
- [ ] Create tournament system
- [ ] Add spectator mode
- [ ] Implement statistics
- [ ] Build leaderboard

### Phase 8: Optimization & Polish (Weeks 17-18)
- [ ] Performance optimization
- [ ] UI/UX improvements
- [ ] Documentation
- [ ] Deployment automation

---

## 6. Performance Targets

### Training Metrics
- **Self-play rate**: 10,000 games/hour
- **Training throughput**: 50,000 positions/second
- **Model improvement**: +50 Elo per day (initial)
- **Convergence**: 2000+ Elo in 30 days

### Inference Metrics
- **Single position analysis**: <100ms
- **Batch analysis**: 1000 positions/second
- **Concurrent games**: 1000+
- **Memory per game**: <50MB

### Quality Metrics
- **Tactical accuracy**: 95%+ on test suite
- **Strategic consistency**: <5% blunder rate
- **Endgame perfection**: 100% on 6-stone positions
- **Opening diversity**: 20+ viable first moves

---

## 7. Testing Strategy

### Unit Tests
```python
test_coverage:
  - Game rules: 100%
  - Neural network: 90%
  - MCTS logic: 95%
  - API endpoints: 100%
```

### Integration Tests
- Self-play pipeline end-to-end
- Training convergence validation
- Model serving latency
- WebSocket real-time sync

### Performance Tests
- Load testing with 1000 concurrent games
- Training speed benchmarks
- Memory leak detection
- GPU utilization optimization

---

## 8. Documentation Requirements

### User Documentation
- Game rules and tutorial
- Web interface guide
- API documentation
- Model training guide

### Developer Documentation
- Architecture overview
- API specifications
- Deployment procedures
- Troubleshooting guide

### Research Documentation
- Training experiments log
- Hyperparameter studies
- Ablation studies
- Performance analysis

---

## 9. Success Criteria

### Technical Success
- [ ] Achieve 2000+ Elo strength
- [ ] <100ms inference latency
- [ ] 99.9% uptime for web service
- [ ] Support 1000+ concurrent users

### User Success
- [ ] Intuitive web interface
- [ ] Engaging gameplay experience
- [ ] Educational analysis tools
- [ ] Active community adoption

### Research Success
- [ ] Discover novel PrimeGo strategies
- [ ] Publish analysis of gameplay patterns
- [ ] Open-source model checkpoints
- [ ] Contribute to Go AI research

---

## 10. Appendices

### A. Configuration Files

**Training Config (config.yaml):**
```yaml
model:
  blocks: 20
  channels: 256
  heads:
    policy: true
    value: true
    ownership: true
    score: true

training:
  batch_size: 1024
  learning_rate: 0.02
  weight_decay: 0.0001
  epochs: 100
  
self_play:
  games_per_iteration: 25000
  simulations: 800
  temperature: 1.0
  
evaluation:
  games: 400
  threshold: 0.55
```

### B. API Specification Sample

```openapi
openapi: 3.0.0
info:
  title: PrimeGo AI API
  version: 1.0.0

paths:
  /api/game/create:
    post:
      summary: Create new game
      requestBody:
        content:
          application/json:
            schema:
              type: object
              properties:
                player_color:
                  type: string
                  enum: [black, white, random]
                ai_model:
                  type: string
                time_control:
                  type: object
      responses:
        200:
          description: Game created
          content:
            application/json:
              schema:
                type: object
                properties:
                  game_id:
                    type: string
                  board_state:
                    type: array
```

### C. Database Schema

```sql
-- Games table
CREATE TABLE games (
    id UUID PRIMARY KEY,
    created_at TIMESTAMP,
    white_player VARCHAR(255),
    black_player VARCHAR(255),
    result VARCHAR(10),
    sgf_record TEXT,
    analysis_data JSONB
);

-- Models table
CREATE TABLE models (
    id UUID PRIMARY KEY,
    version VARCHAR(50),
    elo_rating INTEGER,
    games_played INTEGER,
    checkpoint_path VARCHAR(500),
    metadata JSONB
);

-- Training runs table
CREATE TABLE training_runs (
    id UUID PRIMARY KEY,
    started_at TIMESTAMP,
    completed_at TIMESTAMP,
    games_generated INTEGER,
    positions_trained BIGINT,
    final_loss FLOAT,
    config JSONB
);
```

---

## Contact & Resources

**Project Repository**: github.com/[org]/primego-ai
**Documentation**: primego-ai.readthedocs.io
**Model Checkpoints**: huggingface.co/primego
**Discussion Forum**: discord.gg/primego

---

*This design document is a living document and will be updated as the project evolves.*