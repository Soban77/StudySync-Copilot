import { memo, useEffect, useRef, useState } from "react";
import type { Socket } from "socket.io-client";
import { LoaderCircle, Send, Sparkles } from "lucide-react";

type ChatComposerProps = {
  roomId: string | null;
  roomName: string | null;
  socket: Socket | null;
  sending: boolean;
  onSend: (content: string) => boolean;
};

function ChatComposer({ roomId, roomName, socket, sending, onSend }: ChatComposerProps) {
  const [draft, setDraft] = useState("");
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const resizeFrame = useRef<number | null>(null);
  const lastTypingSentAt = useRef(0);

  useEffect(() => () => {
    if (resizeFrame.current !== null) cancelAnimationFrame(resizeFrame.current);
  }, []);

  function handleChange(value: string) {
    setDraft(value);
    const now = Date.now();
    if (roomId && socket?.connected && now - lastTypingSentAt.current >= 1200) {
      socket.emit("typing", { roomId });
      lastTypingSentAt.current = now;
    }

    if (resizeFrame.current !== null) cancelAnimationFrame(resizeFrame.current);
    resizeFrame.current = requestAnimationFrame(() => {
      const textarea = textareaRef.current;
      if (!textarea) return;
      textarea.style.height = "auto";
      textarea.style.height = `${Math.min(textarea.scrollHeight, 144)}px`;
      textarea.style.overflowY = textarea.scrollHeight > 144 ? "auto" : "hidden";
      resizeFrame.current = null;
    });
  }

  function submit(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const content = draft.trim();
    if (content && roomId && !sending && onSend(content)) setDraft("");
  }

  return (
    <div className="composer-wrap">
      <form className="composer" onSubmit={submit}>
        <textarea
          ref={textareaRef}
          value={draft}
          onChange={(event) => handleChange(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter" && !event.shiftKey) {
              event.preventDefault();
              event.currentTarget.form?.requestSubmit();
            }
          }}
          placeholder={roomName ? `Message ${roomName}...` : "Create a room to start chatting"}
          disabled={!roomId || sending}
          rows={1}
        />
        <div className="composer-actions">
          <span>Press <kbd>↵</kbd> to send · <kbd>⇧ ↵</kbd> for a new line</span>
          <button type="submit" className="send-button" disabled={!draft.trim() || !roomId || sending} aria-label="Send message">
            {sending ? <LoaderCircle className="spin" size={16} /> : <Send size={16} />}
          </button>
        </div>
      </form>
      <div className="composer-note"><Sparkles size={12} /> Be curious, be kind. This is a space to learn together.</div>
    </div>
  );
}

export default memo(ChatComposer);
