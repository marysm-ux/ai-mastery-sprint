def lengthOfLongestSubstring(s: str) -> int:
    char_set = set()
    left = 0
    max_length = 0
    
    for right in range(len(s)):
        # If we see a duplicate, shrink the window from the left until it's valid again
        while s[right] in char_set:
            char_set.remove(s[left])
            left += 1
            
        # Add the new unique character and calculate the current window size
        char_set.add(s[right])
        max_length = max(max_length, right - left + 1)
        
    return max_length

# Test cases
print("Testing Sliding Window...")
print(f"Input 'abcabcbb' -> Output: {lengthOfLongestSubstring('abcabcbb')} (Expected: 3)")
print(f"Input 'bbbbb' -> Output: {lengthOfLongestSubstring('bbbbb')} (Expected: 1)")
print(f"Input 'pwwkew' -> Output: {lengthOfLongestSubstring('pwwkew')} (Expected: 3)")