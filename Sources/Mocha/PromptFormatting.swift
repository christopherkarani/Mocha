public enum PromptFormatting {
    public enum Role: Sendable {
        case system
        case user
        case assistant
    }

    public struct Message: Sendable {
        public let role: Role
        public let content: String

        public init(role: Role, content: String) {
            self.role = role
            self.content = content
        }
    }

    public static func formatConversation(
        architecture: String,
        messages: [Message],
        hasImage: Bool = false,
        imageTokenCount: Int = 256
    ) -> String {
        if architecture.hasPrefix("lfm2") {
            var prompt = "<|startoftext|>"
            for message in messages {
                let role = lfm2RoleName(for: message.role)
                let content = message.content
                prompt += "<|im_start|>\(role)\n\(content)<|im_end|>\n"
            }
            return prompt + "<|im_start|>assistant\n"
        }

        if architecture.hasPrefix("qwen") {
            var prompt = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            for message in messages {
                switch message.role {
                case .user:
                    prompt += "<|im_start|>user\n\(message.content)<|im_end|>\n"
                case .assistant:
                    prompt += "<|im_start|>assistant\n\(message.content)<|im_end|>\n"
                case .system:
                    continue
                }
            }
            return prompt + "<|im_start|>assistant\n"
        }

        var prompt = "<bos>"
        let imageBlock = "<|image>" + String(repeating: "<|image|>", count: imageTokenCount) + "<image|>"
        let lastUserIndex = messages.lastIndex { $0.role == .user }
        for (index, message) in messages.enumerated() {
            switch message.role {
            case .user:
                if hasImage && index == lastUserIndex {
                    prompt += "<|turn>user\n\(imageBlock)\n\(message.content)<turn|>\n"
                } else {
                    prompt += "<|turn>user\n\(message.content)<turn|>\n"
                }
            case .assistant:
                prompt += "<|turn>model\n\(message.content)<turn|>\n"
            case .system:
                continue
            }
        }
        return prompt + "<|turn>model\n"
    }

    public static func formatSingleTurnPrompt(
        architecture: String,
        prompt: String,
        hasImage: Bool = false,
        imageTokenCount: Int = 256
    ) -> String {
        if architecture.hasPrefix("qwen3") {
            return "<|im_start|>user\n\(prompt)<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        }
        if architecture.hasPrefix("lfm2") {
            return "<|startoftext|><|im_start|>user\n\(prompt)<|im_end|>\n<|im_start|>assistant\n"
        }
        if architecture.hasPrefix("qwen") {
            return "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n\(prompt)<|im_end|>\n<|im_start|>assistant\n"
        }
        if hasImage {
            let imageTokens = String(repeating: "<|image|>", count: imageTokenCount)
            return "<bos><|turn>user\n<|image>\(imageTokens)<image|>\n\(prompt)<turn|>\n<|turn>model\n"
        }
        return "<bos><|turn>user\n\(prompt)<turn|>\n<|turn>model\n"
    }

    private static func lfm2RoleName(for role: Role) -> String {
        switch role {
        case .system:
            return "system"
        case .user:
            return "user"
        case .assistant:
            return "assistant"
        }
    }
}
