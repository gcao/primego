import numpy as np
from typing import List, Set, Tuple, Optional, Dict
import hashlib
from collections import deque
from .constants import *


class PrimeGoEngine:
    def __init__(self):
        self.board_state = np.zeros(BOARD_SIZE, dtype=np.int8)
        self.ko_point = -1
        self.move_history = []
        self.captured_count = {BLACK: 0, WHITE: 0}
        self.current_player = BLACK
        self.pass_count = 0
        self.position_history = []
        self._zobrist_table = self._init_zobrist()
        self._current_hash = 0
        
    def _init_zobrist(self) -> np.ndarray:
        np.random.seed(42)
        return np.random.randint(0, 2**63, size=(BOARD_SIZE, 3), dtype=np.uint64)
    
    def get_neighbors(self, point: int) -> List[int]:
        return [
            (point + 1) % BOARD_SIZE,      
            (point - 1) % BOARD_SIZE,      
            (point + 10) % BOARD_SIZE,     
            (point - 10) % BOARD_SIZE      
        ]
    
    def get_group(self, point: int) -> Set[int]:
        if self.board_state[point] == EMPTY:
            return set()
        
        color = self.board_state[point]
        group = set()
        stack = [point]
        
        while stack:
            p = stack.pop()
            if p in group:
                continue
            group.add(p)
            
            for neighbor in self.get_neighbors(p):
                if self.board_state[neighbor] == color and neighbor not in group:
                    stack.append(neighbor)
        
        return group
    
    def get_liberties(self, group: Set[int]) -> Set[int]:
        liberties = set()
        for point in group:
            for neighbor in self.get_neighbors(point):
                if self.board_state[neighbor] == EMPTY:
                    liberties.add(neighbor)
        return liberties
    
    def remove_group(self, group: Set[int], capturing_player: int) -> None:
        color = self.board_state[next(iter(group))]
        
        for point in group:
            self.board_state[point] = EMPTY
            self._current_hash ^= self._zobrist_table[point, color]
        
        self.captured_count[capturing_player] += len(group)
    
    def is_suicide(self, point: int, color: int) -> bool:
        if self.board_state[point] != EMPTY:
            return False
        
        self.board_state[point] = color
        
        has_liberties = False
        for neighbor in self.get_neighbors(point):
            if self.board_state[neighbor] == EMPTY:
                has_liberties = True
                break
            elif self.board_state[neighbor] == color:
                neighbor_group = self.get_group(neighbor)
                if len(self.get_liberties(neighbor_group)) > 0:
                    has_liberties = True
                    break
        
        opponent = WHITE if color == BLACK else BLACK
        captures_something = False
        for neighbor in self.get_neighbors(point):
            if self.board_state[neighbor] == opponent:
                neighbor_group = self.get_group(neighbor)
                if len(self.get_liberties(neighbor_group)) == 0:
                    captures_something = True
                    break
        
        self.board_state[point] = EMPTY
        
        return not has_liberties and not captures_something
    
    def would_violate_superko(self, point: int, color: int) -> bool:
        if point == PASS:
            return False
            
        temp_board = self.board_state.copy()
        temp_hash = self._current_hash
        temp_ko = self.ko_point
        temp_captured = self.captured_count.copy()
        
        self.board_state[point] = color
        self._current_hash ^= self._zobrist_table[point, color]
        
        opponent = WHITE if color == BLACK else BLACK
        captured_groups = []
        for neighbor in self.get_neighbors(point):
            if self.board_state[neighbor] == opponent:
                neighbor_group = self.get_group(neighbor)
                if len(self.get_liberties(neighbor_group)) == 0:
                    captured_groups.append(neighbor_group)
        
        for group in captured_groups:
            self.remove_group(group, color)
        
        result_hash = self._current_hash
        violates = result_hash in self.position_history
        
        self.board_state = temp_board
        self._current_hash = temp_hash
        self.ko_point = temp_ko
        self.captured_count = temp_captured
        
        return violates
    
    def make_move(self, move: int) -> bool:
        if move == PASS:
            self.pass_count += 1
            self.move_history.append((self.current_player, PASS))
            self.current_player = WHITE if self.current_player == BLACK else BLACK
            return True
        
        if move < 0 or move >= BOARD_SIZE:
            return False
        
        if self.board_state[move] != EMPTY:
            return False
        
        if self.is_suicide(move, self.current_player):
            return False
        
        if self.would_violate_superko(move, self.current_player):
            return False
        
        self.pass_count = 0
        
        self.position_history.append(self._current_hash)
        
        self.board_state[move] = self.current_player
        self._current_hash ^= self._zobrist_table[move, self.current_player]
        
        opponent = WHITE if self.current_player == BLACK else BLACK
        captured_groups = []
        for neighbor in self.get_neighbors(move):
            if self.board_state[neighbor] == opponent:
                neighbor_group = self.get_group(neighbor)
                if len(self.get_liberties(neighbor_group)) == 0:
                    captured_groups.append(neighbor_group)
        
        total_captured = 0
        for group in captured_groups:
            total_captured += len(group)
            self.remove_group(group, self.current_player)
        
        if total_captured == 1 and len(captured_groups) == 1:
            self.ko_point = next(iter(captured_groups[0]))
        else:
            self.ko_point = -1
        
        self.move_history.append((self.current_player, move))
        self.current_player = opponent
        
        return True
    
    def get_legal_moves(self) -> List[int]:
        legal_moves = []
        
        for point in range(BOARD_SIZE):
            if self.board_state[point] == EMPTY:
                if not self.is_suicide(point, self.current_player) and \
                   not self.would_violate_superko(point, self.current_player):
                    legal_moves.append(point)
        
        legal_moves.append(PASS)
        
        return legal_moves
    
    def is_terminal(self) -> bool:
        return self.pass_count >= 3
    
    def get_territory(self) -> Dict[int, Set[int]]:
        territory = {BLACK: set(), WHITE: set(), EMPTY: set()}
        visited = set()
        
        for point in range(BOARD_SIZE):
            if self.board_state[point] != EMPTY:
                territory[self.board_state[point]].add(point)
            elif point not in visited:
                region = set()
                border_colors = set()
                stack = [point]
                
                while stack:
                    p = stack.pop()
                    if p in visited:
                        continue
                    visited.add(p)
                    region.add(p)
                    
                    for neighbor in self.get_neighbors(p):
                        if self.board_state[neighbor] == EMPTY and neighbor not in visited:
                            stack.append(neighbor)
                        elif self.board_state[neighbor] != EMPTY:
                            border_colors.add(self.board_state[neighbor])
                
                if len(border_colors) == 1:
                    owner = border_colors.pop()
                    territory[owner].update(region)
                else:
                    territory[EMPTY].update(region)
        
        return territory
    
    def get_score(self) -> Dict[int, float]:
        if not self.is_terminal():
            return {BLACK: 0.0, WHITE: 0.0}
        
        territory = self.get_territory()
        
        black_score = len(territory[BLACK])
        white_score = len(territory[WHITE])
        
        return {BLACK: float(black_score), WHITE: float(white_score)}
    
    def get_winner(self) -> Optional[int]:
        scores = self.get_score()
        if scores[BLACK] > scores[WHITE]:
            return BLACK
        elif scores[WHITE] > scores[BLACK]:
            return WHITE
        else:
            return None
    
    def get_canonical_hash(self) -> int:
        return self._current_hash
    
    def copy(self) -> 'PrimeGoEngine':
        new_engine = PrimeGoEngine()
        new_engine.board_state = self.board_state.copy()
        new_engine.ko_point = self.ko_point
        new_engine.move_history = self.move_history.copy()
        new_engine.captured_count = self.captured_count.copy()
        new_engine.current_player = self.current_player
        new_engine.pass_count = self.pass_count
        new_engine.position_history = self.position_history.copy()
        new_engine._zobrist_table = self._zobrist_table
        new_engine._current_hash = self._current_hash
        return new_engine
    
    def render(self) -> str:
        lines = []
        for row_start in range(0, 101, 10):
            if row_start == 100:
                row = [self.board_state[100]]
                line = f"{row_start:03d} {STONE_CHARS[row[0]]}"
            else:
                row_end = min(row_start + 10, 101)
                row = self.board_state[row_start:row_end]
                line = f"{row_start:03d} " + "".join(STONE_CHARS[stone] for stone in row)
            lines.append(line)
        
        for row_start in range(0, 90, 10):
            row = self.board_state[row_start:row_start + 10]
            line = f"{row_start:03d} " + "".join(STONE_CHARS[stone] for stone in row)
            lines.append(line)
        
        return "\n".join(lines)
    
    def __str__(self) -> str:
        return self.render()