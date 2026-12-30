class Window:
    def __init__(self, width=3):
        if type(width) is not int or width < 1:
            raise ValueError("positive integer width required")
        self.slots = [None]*width
        self.next_position = 0

    def extend(self, values):
        for value in values:
            t = self.next_position
            self.slots[t % len(self.slots)] = (t, value)
            self.next_position += 1

    def read(self):
        end, width = self.next_position, len(self.slots)
        return [self.slots[i % width] for i in range(max(0,end-width),end)]
