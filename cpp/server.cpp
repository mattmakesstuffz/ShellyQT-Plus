#include "engine.hpp"

#include <iostream>
#include <string>
#include <limits>

int main() {
    ShellyEngine shelly;

    // Keep startup messages away from the communication protocol.
    auto* old_buffer = std::cout.rdbuf(std::cerr.rdbuf());

    bool loaded = shelly.load(
        "tokenizer/shelly.model",
        "weights/shelly_25m.bin"
    );

    std::cout.rdbuf(old_buffer);

    if (!loaded) {
        std::cerr << "Could not load ShellyQT+!\n";
        return 1;
    }

    std::string length_line;

    while (std::getline(std::cin, length_line)) {
        try {
            size_t length = std::stoull(length_line);

            if (length > 20000)
                return 1;

            std::string prompt(length, '\0');

            std::cin.read(prompt.data(), length);

            if (static_cast<size_t>(std::cin.gcount()) != length)
                break;

            std::cin.get();

            std::cerr << "PROMPT: [" << prompt << "]\n";
            std::string reply = shelly.generate(prompt, 60);

            // Length-prefixed output allows multiline replies.
            std::cout << reply.size() << '\n';
            std::cout.write(reply.data(), reply.size());
            std::cout << '\n' << std::flush;
        }
        catch (const std::exception& e) {
            std::cerr << "Generation error: " << e.what() << '\n';
            return 1;
        }
    }

    return 0;
}
