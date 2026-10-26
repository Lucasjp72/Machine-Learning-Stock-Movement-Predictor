

print('--- Opening "example.txt" in read mode (r) ---')
with open('example.txt', 'r') as file:
    content = file.read()
    print(f"Content of example.txt:\n{content}")
print("File 'example.txt' successfully read and closed.")


