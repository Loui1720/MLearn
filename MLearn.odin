// MLearn version 1.0
// Released on github, the 3/12/2026 -> format (DD/MM/YYYY)

/*
Welcome to MLearn!

This is a core neural network lib, made using the amazing programming language Odin.
The MLearn lib was made to people who likes to get there mind scratched,
while learning new cool stuff.

MLearn makes it easy to build, train and manipulate neural networks,
while also being very accessable to develop your own functions and fethures.

MLearn is between 90-95% human made, with the rest being AI sublimented.
This is because, im a hardware engineering, not a software engineer!
And this was essentially a project i did, to learn how a neural network works.

MLearn is not at all optimized, but its in a dizent state. So, you choose
how large the network is. MLearn doesnt ask any questions if you want to make
a huge network, whitch can overload your RAM, IF YOU REALLY WANT TO!
You should be find for the most parts.

Remeber to clear your memory by using the given functions, and the delete
function build into odin.

This lib is open source!
So plz, go nuts!

Kind Regards,
Loui Collin-Enoch
*/


// Procs --
/* -----  Create / Save / Load / Destroy  ----- */
// Network_init(net: Net) -> Network                                                            :   Sets the whole neural network up, from a Net struct.
// Network_destroy(network: ^Network)                                                           :   Destroys a network, and frees up the memory. Note: Should always be done if a network has been created or loaded!
// Network_save(network: Network, filename: string)                                             :   Saves the current network as a .json object.
// Network_load(filename: string) -> Network                                                    :   Loads a network from a .json object.

/* -----  Scramble / Errors / Training  ----- */
// Network_scramble(network: ^Network, min, max: f32)                                           :   Fills a network with random values between min and max.
// GetMeanSquaredError(network: Network, desiredOutput: []f32) -> f32                           :   Returns the Mean Squar Error.
// GetSoftMaxOutput(network: Network) -> []f32                                                  :   Returns a list of how wrong each output was, from its prediction.
// Train(network: ^Network, trainingInput: []f32, desiredOutput: []f32, learnConst: f32)        :   Takes an input and the desired output, and trains the network with it.

/* -----  Printing results  ----- */
// PrintRes(network: Network)                                                                   :   Prints all the outputs of the last neuronLayer.

/* -----  !!!!!!!!!!!!!!!!!  ----- */
/* -----  ! Dev functions !  ----- */
/* -----  !!!!!!!!!!!!!!!!!  ----- */
// NeuronProc(neuron: ^Neuron, bias: f32)                                                       :   Takes a pointer to a Neuron, and calculates all its bahaiviors.
// NeuronLayerProc(neuron_count, input_count: int) -> NeuronLayer                               :   Creates a neural layer of Neuron structs.
// ReLu(x: f32) -> f32                                                                          :   Activates if x > 0.
// Activate(network: Network, x: f32) -> f32                                                    :   Contains and handles the activation function choosen by the Net struct decleration.
// GetOutput(network: Network) -> []f32                                                         :   Returns a list of all the possible outputs.
// GetNeuronOutput(neuron: ^Neuron)                                                             :   Calculates the neural output from its inputs and weights. Note: It does not calculate using the bias!
// Forward(network: ^Network, inputValue: []f32)                                                :   Takes an input list, and goes through the whole network.
// ActivateDerivative(network: Network, output: f32) -> f32                                     :   Is used in the backpropagation learning.
// BackProp(network: ^Network, desiredOutput: []f32, learnConst: f32)                           :   Is used to train the network, so it performs better.
// RandomNum(min, max: f32) -> f32                                                              :   Returns a random number between min and max.
// FillRandomNumList(list: ^[]f32, min, max: f32)                                               :   Fills a list with random numbers between min and max.


package MLearn

import "core:math"
import "core:math/rand"
import "core:encoding/json"
import "core:os"
import "core:fmt"

// Enums ---
Activation :: enum {
    ReLu,
    Sigmoid,
    Tanh,
}

// Structs ---
Neuron :: struct {
    inputs: []f32,
    weights: []f32,
    output: f32
}

NeuronLayer :: struct {
    vec: []Neuron,
    bias: f32,
}

Net :: struct {
    input_count: int,
    dim: []int,
    activation: Activation,
}

Network :: struct {
    neuronLayers: []NeuronLayer,
    activation: Activation
}

// Procs ---

// NeuronProc(neuron: ^Neuron, bias: f32) : Takes a pointer to a Neuron, and calculates all its bahaiviors.
NeuronProc :: proc(neuron: ^Neuron, bias: f32) {
    sum: f32
    for i in 0..<len(neuron.inputs) {
        sum += neuron.inputs[i] * neuron.weights[i]
    }
    sum += bias
    neuron.output = sum
}

// NeuronLayerProc(neuron_count, input_count: int) -> NeuronLayer : Creates a neural layer of Neuron structs.
NeuronLayerProc :: proc(neuron_count, input_count: int) -> NeuronLayer {
    layer: NeuronLayer
    layer.vec = make([]Neuron, neuron_count)

    for &neuron in layer.vec {
        neuron.inputs = make([]f32, input_count)
        neuron.weights = make([]f32, input_count)
    }

    return layer
}

// Network_init(net: Net) -> Network : Sets the whole neural network up, from a Net struct.
Network_init :: proc(net: Net) -> Network {
    network: Network
    network.neuronLayers = make([]NeuronLayer, len(net.dim))
    network.activation = net.activation

    for dim, i in net.dim {
        input_count := net.input_count

        if i > 0 {
            input_count = net.dim[i-1]
        }

        network.neuronLayers[i] = NeuronLayerProc(dim, input_count)
    }

    return network
}

// Network_scramble(network: ^Network, min, max: f32) : Fills a network with random values between min and max.
Network_scramble :: proc(network: ^Network, min, max: f32) {
    for &layer, idx in network.neuronLayers {
        if idx != 0 {
            layer.bias = RandomNum(min, max)
        }

        for &neuron in layer.vec {
            for i in 0..<len(neuron.weights) {
                neuron.weights[i] = RandomNum(min, max)
            }
        }
    }
}

// ReLu(x: f32) -> f32 : Activates if x > 0.
ReLu :: proc(x: f32) -> f32 {
    if (x <= 0.) {
        return 0.
    }
    else {
        return x
    }
}

// Activate(network: Network, x: f32) -> f32 : Contains and handles the activation function choosen by the Net struct decleration.
Activate :: proc(network: Network, x: f32) -> f32 {
    y: f32
    switch network.activation {
        case .ReLu:
            y = ReLu(x)
        
        case .Sigmoid:

        case .Tanh:
        
    }
    return y
}

// GetNeuronOutput(neuron: ^Neuron) : Calculates the neural output from its inputs and weights. Note: It does not calculate using the bias!
GetNeuronOutput :: proc(neuron: ^Neuron) {
    sum: f32
    for i in 0..<len(neuron.inputs) {
        sum += neuron.inputs[i] * neuron.weights[i]
    }
    neuron.output = sum
}

// Forward(network: ^Network, inputValue: []f32) : Takes an input list, and goes through the whole network.
Forward :: proc(network: ^Network, inputValue: []f32) {
    if len(network.neuronLayers) == 0 {
        return
    }

    first_layer := &network.neuronLayers[0]

    for &neuron in network.neuronLayers[0].vec {
        assert(len(neuron.inputs) == len(inputValue))
        copy(neuron.inputs, inputValue)
    }

    for i in 0..<len(network.neuronLayers) {
        layer := &network.neuronLayers[i]

        for &neuron in layer.vec {
            assert(len(neuron.inputs) == len(neuron.weights))
            NeuronProc(&neuron, layer.bias)
            neuron.output = Activate(network^, neuron.output)
        }

        if i < len(network.neuronLayers)-1 {
            next_layer := &network.neuronLayers[i+1]

            for &neuron in next_layer.vec {
                assert(len(neuron.inputs) == len(layer.vec))

                for k in 0..<len(layer.vec) {
                    neuron.inputs[k] = layer.vec[k].output
                }
            }
        }
    }
}

// GetOutput(network: Network) -> []f32 : Returns a list of all the possible outputs.
GetOutputs :: proc(network: Network) -> []f32 {
    if len(network.neuronLayers) == 0 {
        return nil
    }

    lastLayerIndex := len(network.neuronLayers) - 1
    lastLayer := network.neuronLayers[lastLayerIndex]

    outputs := make([]f32, len(lastLayer.vec))

    for neuron, i in lastLayer.vec {
        outputs[i] = neuron.output
    }

    return outputs
}

// GetMeanSquaredError(network: Network, desiredOutput: []f32) -> f32 : Returns the Mean Squar Error.
GetMeanSquaredError :: proc(network: Network, desiredOutput: []f32) -> f32 {
    outputs := GetOutputs(network)
    defer delete(outputs)
    assert(len(outputs) == len(desiredOutput))
    error: f32
    sum: f32

    if len(outputs) == 0 {
        return 0
    }

    for output, i in outputs {
        sum = desiredOutput[i] - output
        error += sum * sum
    }

    return error / f32(len(outputs))
}

// GetSoftMaxOutput(network: Network) -> []f32 : Returns a list of how wrong each output was, from its prediction.
GetSoftMaxOutput :: proc(network: Network) -> []f32 {
    outputs := GetOutputs(network)
    defer delete(outputs)

    softMaxSum: f32
    softMaxOutput := make([]f32, len(outputs))
    
    if len(outputs) == 0 {
        panic("No output for GetSoftMax to use!")
    }

    for output in outputs {
        softMaxSum += math.exp(output)
    }

    for output, i in outputs {
        softMaxOutput[i] = math.exp(output) / softMaxSum
    }

    return softMaxOutput
}

// ActivateDerivative(network: Network, output: f32) -> f32 : Is used in the backpropagation learning.
ActivateDerivative :: proc(network: Network, output: f32) -> f32 {
    switch network.activation {
        case .ReLu:
            return output > 0 ? 1.0 : 0.0

        case .Sigmoid:
            return output * (1.0 - output)

        case .Tanh:
            return 1.0 - output * output
    }

    return 0
}

// BackProp(network: ^Network, desiredOutput: []f32, learnConst: f32) : Is used to train the network, so it performs better.
BackProp :: proc(network: ^Network, desiredOutput: []f32, learnConst: f32) {
    layerCount := len(network.neuronLayers)

    if layerCount == 0 {
        return
    }

    // Calculate output layer errors.
    lastIndex := layerCount - 1
    lastLayer := &network.neuronLayers[lastIndex]

    assert(len(lastLayer.vec) == len(desiredOutput))

    deltas := make([][]f32, layerCount)
    defer {
        for &delta in deltas {
            delete(delta)
        }
        delete(deltas)
    }

    for i in 0..<layerCount {
        deltas[i] = make([]f32, len(network.neuronLayers[i].vec))
    }

    // 1. Calculate output layer gradients.
    for neuron, i in lastLayer.vec {
        error := neuron.output - desiredOutput[i]

        deltas[lastIndex][i] =
            (2.0 / f32(len(lastLayer.vec))) *
            error *
            ActivateDerivative(network^, neuron.output)
    }

    // 2. Calculate hidden layer gradients backwards.
    for reverseIndex in 0..<lastIndex {
        i := lastIndex - 1 - reverseIndex

        layer := &network.neuronLayers[i]
        nextLayer := &network.neuronLayers[i+1]

        for neuron, j in layer.vec {
            error: f32

            for nextNeuron, k in nextLayer.vec {
                error += nextNeuron.weights[j] * deltas[i+1][k]
            }

            deltas[i][j] =
                error * ActivateDerivative(network^, neuron.output)
        }
    }

    // 3. Update weights and biases.
    for layerIndex in 0..<layerCount {
        layer := &network.neuronLayers[layerIndex]

        biasGradient: f32

        for &neuron, neuronIndex in layer.vec {
            delta := deltas[layerIndex][neuronIndex]

            biasGradient += delta

            for weightIndex in 0..<len(neuron.weights) {
                neuron.weights[weightIndex] -=
                    learnConst *
                    delta *
                    neuron.inputs[weightIndex]
            }
        }

        // Your current architecture has one shared bias per layer.
        layer.bias -= learnConst * biasGradient
    }
}

// Train(network: ^Network, trainingInput: []f32, desiredOutput: []f32, learnConst: f32) : Takes an input and the desired output, and trains the network with it.
Train :: proc(network: ^Network, trainingInput: []f32, desiredOutput: []f32, learnConst: f32) {
    Forward(network, trainingInput)

    BackProp(
        network,
        desiredOutput,
        learnConst,
    )
}

// RandomNum(min, max: f32) -> f32 : Returns a random number between min and max.
RandomNum :: proc(min, max: f32) -> f32 {
    return rand.float32_range(min, max)
}

// FillRandomNumList(list: ^[]f32, min, max: f32) : Fills a list with random numbers between min and max.
FillRandomNumList :: proc(list: ^[]f32, min, max: f32) {
    for i in 0..<len(list^) {
        list^[i] = RandomNum(min, max)
    }
}

// Network_destroy(network: ^Network) : Destroys a network, and frees up the memory. Note: Should always be done if a network has been created or loaded!
Network_destroy :: proc(network: ^Network) {
    for &layer in network.neuronLayers {
        for &neuron in layer.vec {
            delete(neuron.inputs)
            delete(neuron.weights)

            neuron.inputs = nil
            neuron.weights = nil
        }

        delete(layer.vec)
        layer.vec = nil
    }

    delete(network.neuronLayers)
    network.neuronLayers = nil
}

// Network_save(network: Network, filename: string) : Saves the current network as a .json object.
Network_save :: proc(network: Network, filename: string) {
    data, marshal_err := json.marshal(network)
    if marshal_err != nil {
        fmt.println("JSON serialization failed:", marshal_err)
        return
    }
    defer delete(data)

    write_err := os.write_entire_file(filename, data)
    if write_err != nil {
        fmt.println("Failed to write JSON file:", write_err)
        return
    }

    fmt.println("Network saved to", filename)
}

// Network_load(filename: string) -> Network : Loads a network from a .json object.
Network_load :: proc(filename: string) -> Network {
    network: Network

    data, read_err := os.read_entire_file(filename, context.allocator)
    if read_err != nil {
        fmt.println("Failed to read JSON file:", read_err)
        return network
    }
    defer delete(data)

    unmarshal_err := json.unmarshal(data, &network)
    if unmarshal_err != nil {
        fmt.println("JSON deserialization failed:", unmarshal_err)
        return network
    }

    return network
}

// PrintRes(network: Network) : Prints all the outputs of the last neuronLayer.
PrintRes :: proc(network: Network) {
    lastLayerSize: int = len(network.neuronLayers) - 1
    for neuron, i in network.neuronLayers[lastLayerSize].vec {
        fmt.println("Output", i, ":", neuron.output)
    }
}