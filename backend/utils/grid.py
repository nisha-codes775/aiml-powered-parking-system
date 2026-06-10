import random
import string

class ParkingGrid:
    def __init__(self, size=10):
        self.size = size
        # 0 = empty road, 1 = obstacle, 2 = occupied slot, 3 = free parking slot
        # Now stores dicts: {"type": 0, "car_id": None}
        self.grid = [[{"type": 0, "car_id": None} for _ in range(size)] for _ in range(size)]
        self.start_pos = (0, 0)
        self.slots = []

    def generate_car_id(self):
        return str(random.randint(1000, 9999))

    def generate_random(self, num_obstacles=15, num_occupied=10, num_free=15):
        self.grid = [[{"type": 0, "car_id": None} for _ in range(self.size)] for _ in range(self.size)]
        self.slots = []
        self.start_pos = (0, 0)
        
        def place_randomly(cell_type, count):
            placed = 0
            while placed < count:
                r = random.randint(0, self.size - 1)
                c = random.randint(0, self.size - 1)
                if self.grid[r][c]["type"] == 0 and (r, c) != self.start_pos:
                    car_id = self.generate_car_id() if cell_type == 2 else None
                    self.grid[r][c] = {"type": cell_type, "car_id": car_id}
                    if cell_type in [2, 3]:
                        self.slots.append((r, c))
                    placed += 1

        place_randomly(1, num_obstacles)
        place_randomly(2, num_occupied)
        place_randomly(3, num_free)
        
        return self.grid, self.start_pos
        
    def get_occupancy_rate(self):
        if not self.slots: return 0.0
        occupied_count = sum(1 for r in range(self.size) for c in range(self.size) if self.grid[r][c]["type"] == 2)
        return occupied_count / len(self.slots)

    def get_parked_cars(self):
        cars = []
        for r in range(self.size):
            for c in range(self.size):
                if self.grid[r][c]["type"] == 2 and self.grid[r][c]["car_id"]:
                    cars.append({"row": r, "col": c, "id": self.grid[r][c]["car_id"]})
        return cars

    def add_vehicle(self, r, c, car_id):
        if not (0 <= r < self.size and 0 <= c < self.size): return False
        cell = self.grid[r][c]
        if cell["type"] == 3:
            cell["type"] = 2
            cell["car_id"] = car_id if car_id else self.generate_car_id()
            return True
        return False

    def remove_vehicle(self, r, c):
        if not (0 <= r < self.size and 0 <= c < self.size): return False
        cell = self.grid[r][c]
        if cell["type"] == 2:
            cell["type"] = 3
            cell["car_id"] = None
            return True
        return False

    def remove_vehicle_by_id(self, car_id):
        for r in range(self.size):
            for c in range(self.size):
                if self.grid[r][c]["type"] == 2 and self.grid[r][c]["car_id"] == car_id:
                    self.grid[r][c]["type"] = 3
                    self.grid[r][c]["car_id"] = None
                    return True
        return False

