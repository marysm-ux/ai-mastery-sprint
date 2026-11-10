def search(nums, target):
    left = 0
    right = len(nums) - 1
    
    while left <= right:
        # Find the middle point of the current search window
        mid = (left + right) // 2
        
        if nums[mid] == target:
            return mid # Target found
        elif nums[mid] < target:
            # Target is larger, discard the left half
            left = mid + 1
        else:
            # Target is smaller, discard the right half
            right = mid - 1
            
    return -1 # Target not found

print("Testing O(log n) Binary Search...")
print(f"Array: [-1,0,3,5,9,12], Target: 9 -> Index: {search([-1,0,3,5,9,12], 9)} (Expected: 4)")
print(f"Array: [-1,0,3,5,9,12], Target: 2 -> Index: {search([-1,0,3,5,9,12], 2)} (Expected: -1)")