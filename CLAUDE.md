# PrimeGo AI Project Context for Claude

## Project Overview

This is a PrimeGo AI system implementing AlphaZero/KataGo-style deep reinforcement learning for PrimeGo (质棋), a Go variant played on a 101-point torus.

## Key Concepts

### PrimeGo Rules
- **Board**: 101 points (prime number) arranged as a torus (no edges)
- **Topology**: Every point has exactly 4 neighbors via modular arithmetic
  - East: `(i+1) % 101`
  - West: `(i-1) % 101`  
  - North: `(i+10) % 101`
  - South: `(i-10) % 101`
- **Scoring**: Chinese rules (area counting)
- **Ko Rule**: Positional superko (no board position repetition)
- **Game End**: Three consecutive passes

### Current Implementation Status

✅ **Phase 1: Core Engine (COMPLETE)**
- Full game rules with modular arithmetic
- Zobrist hashing for position caching
- Capture mechanics and suicide prevention
- Positional superko detection
- Territory calculation
- Comprehensive test suite

🚧 **Phase 2: Neural Network (IN PROGRESS)**
- ResNet architecture (20 blocks, 256 channels)
- Multi-head outputs (policy, value, ownership, score)
- Feature extraction (32 input planes)

## Code Architecture

```
src/
├── core/           # Game engine (COMPLETE)
│   ├── engine.py   # PrimeGoEngine class
│   └── constants.py # Game constants
├── neural/         # Neural network (TODO)
├── mcts/           # Tree search (TODO)
├── training/       # Training pipeline (TODO)
├── evaluation/     # Model evaluation (TODO)
├── api/            # REST API (TODO)
└── web/            # Web interface (TODO)
```

## Key Classes and Methods

### PrimeGoEngine (src/core/engine.py)
- `make_move(move: int)`: Execute a move (0-100 or PASS=-1)
- `get_legal_moves()`: Returns list of valid moves
- `get_neighbors(point: int)`: Get 4 neighbors with modular arithmetic
- `get_group(point: int)`: Find connected group of stones
- `get_liberties(group: Set[int])`: Count empty neighbors
- `is_suicide(point: int, color: int)`: Check if move is suicide
- `would_violate_superko(point: int, color: int)`: Check Ko rule
- `get_score()`: Calculate final scores (Chinese rules)
- `render()`: Display board state

## Testing Commands

```bash
# Activate virtual environment
source venv/bin/activate

# Run all tests
python -m pytest tests/ -v

# Run specific test
python -m pytest tests/test_engine.py::TestPrimeGoEngine::test_capture -v

# Run with coverage
python -m pytest tests/ --cov=src --cov-report=html
```

## Development Guidelines

### Code Style
- Type hints for all function parameters and returns
- Numpy arrays for board representation
- Modular arithmetic for all neighbor calculations
- No hardcoded edge cases (board is edgeless)

### Testing Requirements
- Unit tests for all game rules
- Edge cases: wraparound, captures, Ko situations
- Performance benchmarks for MCTS simulations

### Performance Targets
- Engine: <1ms per move validation
- MCTS: 800-1600 simulations per move
- Neural network: <100ms inference
- Training: 50k positions/second throughput

## Common Issues and Solutions

### Issue: Neighbor calculation errors
**Solution**: Always use modular arithmetic `% 101`, never assume edges

### Issue: Group connectivity on torus
**Solution**: Groups can wrap around; point 0 connects to point 100

### Issue: Ko detection
**Solution**: Store full position hashes, not just last move

### Issue: Territory calculation 
**Solution**: Use flood-fill considering torus topology

## Next Implementation Steps

1. **Neural Network Architecture**
   - Implement ResNet blocks with circular padding
   - Create multi-head outputs
   - Feature extraction pipeline

2. **MCTS Integration**
   - Node expansion with NN evaluation
   - Virtual losses for parallelization
   - Dirichlet noise at root

3. **Self-Play Pipeline**
   - Distributed game generation
   - Position buffer management
   - Asynchronous model updates

## Useful Commands for Development

```bash
# Create new module
mkdir -p src/neural
touch src/neural/__init__.py

# Format code
black src/ tests/

# Type checking
mypy src/

# Generate requirements
pip freeze > requirements.txt

# Profile performance
python -m cProfile -o profile.stats src/core/engine.py
```

## Resources

- **Design Document**: design.md
- **Game Rules**: prime-go-rules.md  
- **AlphaZero Paper**: https://arxiv.org/abs/1712.01815
- **KataGo Paper**: https://arxiv.org/abs/1902.10565

## Important Notes

- The board is a TRUE torus - no edges or corners exist
- All 101 points are topologically equivalent
- Modular arithmetic is critical for correctness
- Chinese scoring counts stones + territory
- Positional superko prevents ANY position repetition

## Contact for Questions

When working on this project, refer to:
1. design.md for system architecture
2. prime-go-rules.md for game rules
3. tests/test_engine.py for usage examples