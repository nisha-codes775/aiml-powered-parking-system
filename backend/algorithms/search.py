import time
from collections import deque
import heapq

# Directions for 4-way movement (Up, Down, Left, Right)
DIRECTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]

def is_valid(grid, r, c):
    if not (0 <= r < len(grid) and 0 <= c < len(grid[0])): return False
    cell_type = grid[r][c]["type"]
    # Obstacles (1) and Occupied cars (2) are blockers. Roads (0) and Free slots (3) are walkable.
    return cell_type != 1 and cell_type != 2

def reconstruct_path(came_from, current):
    path = []
    while current in came_from:
        path.append(current)
        current = came_from[current]
    path.append(current) # start pos
    path.reverse()
    return path

def bfs(grid, start):
    start_time = time.time()
    queue = deque([start])
    visited = set([start])
    came_from = {}
    
    while queue:
        current = queue.popleft()
        r, c = current
        
        if grid[r][c]["type"] == 3: # Found free slot
            path = reconstruct_path(came_from, current)
            exec_time = time.time() - start_time
            return {"path": path, "cost": len(path) - 1, "time": exec_time, "found": True}
            
        for dr, dc in DIRECTIONS:
            nr, nc = r + dr, c + dc
            if is_valid(grid, nr, nc) and (nr, nc) not in visited:
                queue.append((nr, nc))
                visited.add((nr, nc))
                came_from[(nr, nc)] = current
                
    return {"path": [], "cost": 0, "time": time.time() - start_time, "found": False}

def dfs(grid, start):
    start_time = time.time()
    stack = [start]
    visited = set([start])
    came_from = {}
    
    while stack:
        current = stack.pop()
        r, c = current
        
        if grid[r][c]["type"] == 3:
            path = reconstruct_path(came_from, current)
            exec_time = time.time() - start_time
            return {"path": path, "cost": len(path) - 1, "time": exec_time, "found": True}
            
        for dr, dc in DIRECTIONS:
            nr, nc = r + dr, c + dc
            if is_valid(grid, nr, nc) and (nr, nc) not in visited:
                stack.append((nr, nc))
                visited.add((nr, nc))
                came_from[(nr, nc)] = current
                
    return {"path": [], "cost": 0, "time": time.time() - start_time, "found": False}

def manhattan(p1, p2):
    return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])

def get_nearest_goal(grid, start):
    goals = []
    for r in range(len(grid)):
        for c in range(len(grid[0])):
            if grid[r][c]["type"] == 3:
                goals.append((r, c))
    if not goals: return None
    return min(goals, key=lambda g: manhattan(start, g))

def greedy_bfs(grid, start):
    start_time = time.time()
    goal = get_nearest_goal(grid, start)
    if not goal:
        return {"path": [], "cost": 0, "time": time.time() - start_time, "found": False}
        
    pq = [(manhattan(start, goal), start)]
    visited = set([start])
    came_from = {}
    
    while pq:
        _, current = heapq.heappop(pq)
        r, c = current
        
        if grid[r][c]["type"] == 3:
            path = reconstruct_path(came_from, current)
            exec_time = time.time() - start_time
            return {"path": path, "cost": len(path) - 1, "time": exec_time, "found": True}
            
        for dr, dc in DIRECTIONS:
            nr, nc = r + dr, c + dc
            if is_valid(grid, nr, nc) and (nr, nc) not in visited:
                heapq.heappush(pq, (manhattan((nr, nc), goal), (nr, nc)))
                visited.add((nr, nc))
                came_from[(nr, nc)] = current
                
    return {"path": [], "cost": 0, "time": time.time() - start_time, "found": False}

def a_star(grid, start):
    start_time = time.time()
    goal = get_nearest_goal(grid, start)
    if not goal:
        return {"path": [], "cost": 0, "time": time.time() - start_time, "found": False}
        
    pq = [(manhattan(start, goal), 0, start)] # f_score, g_score, node
    visited = set([start])
    came_from = {}
    g_score = {start: 0}
    
    while pq:
        _, current_g, current = heapq.heappop(pq)
        r, c = current
        
        if grid[r][c]["type"] == 3:
            path = reconstruct_path(came_from, current)
            exec_time = time.time() - start_time
            return {"path": path, "cost": len(path) - 1, "time": exec_time, "found": True}
            
        for dr, dc in DIRECTIONS:
            nr, nc = r + dr, c + dc
            if is_valid(grid, nr, nc):
                tentative_g = current_g + 1
                if (nr, nc) not in g_score or tentative_g < g_score[(nr, nc)]:
                    g_score[(nr, nc)] = tentative_g
                    f_score = tentative_g + manhattan((nr, nc), goal)
                    heapq.heappush(pq, (f_score, tentative_g, (nr, nc)))
                    visited.add((nr, nc))
                    came_from[(nr, nc)] = current
                    
    return {"path": [], "cost": 0, "time": time.time() - start_time, "found": False}

def is_reachable(grid, start, target):
    if not is_valid(grid, target[0], target[1]): return False
    queue = deque([start])
    visited = set([start])
    while queue:
        r, c = queue.popleft()
        if (r, c) == target: return True
        for dr, dc in DIRECTIONS:
            nr, nc = r + dr, c + dc
            if is_valid(grid, nr, nc) and (nr, nc) not in visited:
                visited.add((nr, nc))
                queue.append((nr, nc))
    return False