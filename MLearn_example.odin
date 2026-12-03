package MLearn

import "core:fmt"


TrainingInputs: [16][4]f32 = {
    { 0, 0, 0, 0 },
    { 0, 0, 0, 1 },
    { 0, 0, 1, 0 },
    { 0, 0, 1, 1 },
    { 0, 1, 0, 0 },
    { 0, 1, 0, 1 },
    { 0, 1, 1, 0 },
    { 0, 1, 1, 1 },
    { 1, 0, 0, 0 },
    { 1, 0, 0, 1 },
    { 1, 0, 1, 0 },
    { 1, 0, 1, 1 },
    { 1, 1, 0, 0 },
    { 1, 1, 0, 1 },
    { 1, 1, 1, 0 },
    { 1, 1, 1, 1 }
}

DesiredOutputs: [16][1]f32 = {
    { 0 },
    { 1 },
    { 2 },
    { 3 },
    { 4 },
    { 5 },
    { 6 },
    { 7 },
    { 8 },
    { 9 },
    { 10 },
    { 11 },
    { 12 },
    { 13 },
    { 14 },
    { 15 },
}

input: []f32 = {
    1, 0, 0, 1
}


main :: proc() {
    // size: []int = { 4, 8, 4, 1 }

    // net := Net {
    //     input_count = 4,
    //     dim = size,
    //     activation = .ReLu
    // }

    // network := Network_init(net)
    // network := Network_load("model.json")
    // defer Network_destroy(&network)

    // Network_scramble(&network, -1, 1)
    // Forward(&network, input)
    // PrintRes(network)
    // softmax := GetSoftMaxOutput(network)
    // defer delete(softmax)
    // fmt.println("SoftMax:", softmax)

    // for i in 0..< 100 {
    //     Train(&network, {0, 1, 0, 0}, {4}, 0.0015)
    //     PrintRes(network)
    // }

    // Network_save(network, "model.json")
}