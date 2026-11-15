def isValid(s):
    # Stack (LIFO) to track opening brackets
    stack = []
    # Hash Map matching closing brackets to their required opening brackets
    bracket_map = {")": "(", "}": "{", "]": "["}
    
    for char in s:
        if char in bracket_map:
            # Pop the top element if stack is not empty, else assign a dummy value
            top_element = stack.pop() if stack else '#'
            
            if bracket_map[char] != top_element:
                return False
        else:
            # It's an opening bracket, push onto the stack
            stack.append(char)
            
    # Valid only if no unclosed brackets remain in the stack
    return not stack

print("Testing O(n) Stack & Hash Map Parser (Valid Parentheses)...")
print(f"Input: '()[]{{}}' -> Valid: {isValid('()[]{}')} (Expected: True)")
print(f"Input: '([)]'   -> Valid: {isValid('([)]')} (Expected: False)")
print(f"Input: '{{[]}}'   -> Valid: {isValid('{[]}')} (Expected: True)")