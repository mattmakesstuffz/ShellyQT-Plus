const messages = document.getElementById("messages");
const form = document.getElementById("chat-form");
const input = document.getElementById("input");
const chatList = document.getElementById("chat-list");
const newButton = document.getElementById("new-chat");
const title = document.getElementById("chat-title");

let chats = JSON.parse(localStorage.getItem("shelly_chats") || "[]");
let activeChat = null;

function save() {
    localStorage.setItem("shelly_chats", JSON.stringify(chats));
}

function createChat() {
    const chat = {
        id: Date.now().toString() + Math.random(),
        name: "New chat",
        messages: []
    };

    chats.unshift(chat);
    activeChat = chat.id;
    save();
    render();
    input.focus();
}

function getChat() {
    return chats.find(chat => chat.id === activeChat);
}

function addMessage(role, text) {
    const bubble = document.createElement("div");
    bubble.className = "message " + role;
    bubble.textContent = text;
    messages.appendChild(bubble);
    messages.scrollTop = messages.scrollHeight;
}

function render() {
    chatList.replaceChildren();

    chats.forEach(chat => {
        const item = document.createElement("div");
        item.className = "chat-item" +
            (chat.id === activeChat ? " active" : "");

        const select = document.createElement("button");
        select.className = "chat-select";
        select.textContent = chat.name;
        select.onclick = () => {
            activeChat = chat.id;
            render();
        };

        const remove = document.createElement("button");
        remove.className = "chat-action";
        remove.textContent = "×";
        remove.title = "Delete chat";
        remove.onclick = () => {
            chats = chats.filter(c => c.id !== chat.id);
            if (activeChat === chat.id) {
                activeChat = chats[0]?.id || null;
            }
            if (!activeChat) createChat();
            else {
                save();
                render();
            }
        };

        item.append(select, remove);
        chatList.appendChild(item);
    });

    messages.replaceChildren();

    const chat = getChat();
    title.textContent = chat?.name || "New chat";

    if (chat) {
        chat.messages.forEach(message =>
            addMessage(message.role, message.text)
        );
    }
}

newButton.addEventListener("click", createChat);

document.getElementById("menu-button")?.addEventListener("click", () => {
    document.getElementById("sidebar").classList.toggle("hidden");
});

form.addEventListener("submit", async event => {
    event.preventDefault();

    const message = input.value.trim();
    if (!message) return;

    if (!activeChat) createChat();

    const chat = getChat();
    const history = chat.messages.map(m => ({
        role: m.role,
        text: m.text
    }));

    chat.messages.push({ role: "user", text: message });


    input.value = "";
    save();
    render();

    const typing = document.createElement("div");
    typing.className = "message typing";
    typing.textContent = "Shelly is thinking...";
    messages.appendChild(typing);

    try {
        const response = await fetch("/chat", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ message, history })
        });

        const data = await response.json();
        typing.remove();

        chat.messages.push({
            role: "shelly",
            text: data.reply || "Shelly couldn't reply."
        });

        save();
        render();

        if (history.length === 0) {
            try {
                const titleResponse = await fetch("/title", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ message })
                });

                const titleData = await titleResponse.json();
                if (titleData.title) {
                    chat.name = titleData.title;
                    save();
                    render();
                }
            } catch (titleError) {
                console.error("Title generation failed:", titleError);
            }
        }
    } catch (error) {
        typing.remove();
        addMessage("shelly", "Connection error!");
        console.error(error);
    }
});

if (chats.length === 0) createChat();
else {
    activeChat = chats[0].id;
    render();
}
