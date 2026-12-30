import torch
import json

def assemble_tensor(shape, data):
    return torch.tensor(data).reshape(shape)

def evaluate(op, input_list, output):

    if op == "add":
        a = input_list[0]
        b = input_list[1]
        out =  a + b

        return torch.equal(out, output)

    if op == "sub":
        a = input_list[0]
        b = input_list[1]
        out =  a - b

        return torch.equal(out, output)

def pytroch_oracle_test(jsonfile):
    with open(jsonfile) as file:
        data = json.load(file)["function_test"]


    for i in range(len(data)):
        input_list = []

        current = data[i]
        op = current["op"]
        shapes = current["shapes"]
        inputs = current["inputs"]
        output = current["outputs"]
        size = len(shapes)

        if size != len(inputs):
            raise ValueError(f"Shapes[] of len:{size} does not match inputs[] of len:{len(inputs)} at {i} for op:{op}")
        

        for j in range(size):
            input_list.append(assemble_tensor(shapes[j], inputs[j]))
            output = assemble_tensor(shapes[size - 1], output)

        print("ReVamp Vs. Pytorch Correctness Test")

        print(f" Testing Function: {op}")
        result = evaluate(op, input_list, output)

        if result:
            print("     PASSED")
        else:
            print("     FAILED")

    
    


if __name__ == "__main__":
    pytroch_oracle_test("test.json")