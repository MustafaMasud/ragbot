import axios from 'axios'
import { useEffect, useRef, useState } from 'react'
import type { ChangeEvent, FormEvent, KeyboardEvent } from 'react'
import './App.css'

type Message = {
  id: string
  role: 'assistant' | 'user'
  text: string
}

type RequestStage = 'thinking' | 'streaming' | null

const api = axios.create({
  baseURL: import.meta.env.VITE_API_BASE_URL || 'http://localhost:5000',
})

const supportedExtensions = ['pdf']
const suggestedQuestions = [
  'What are the key takeaways?',
  'Can you summarize this for me?',
  'What should I know before getting started?',
]

function getErrorMessage(error: unknown) {
  if (axios.isAxiosError(error)) {
    const detail = error.response?.data?.detail
    if (typeof detail === 'string') return detail
    if (typeof error.response?.data?.message === 'string') {
      return error.response.data.message
    }
    return error.message || 'The request could not be completed.'
  }

  if (error instanceof Error) return error.message
  return 'The request could not be completed.'
}

async function readChatStream(
  stream: ReadableStream<Uint8Array>,
  onText: (text: string) => void,
  signal?: AbortSignal,
) {
  const reader = stream.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  let responseText = ''
  const cancelReader = () => {
    void reader.cancel()
  }
  signal?.addEventListener('abort', cancelReader, { once: true })

  const processEvent = (event: string) => {
    const data = event
      .split(/\r?\n/)
      .filter((line) => line.startsWith('data:'))
      .map((line) => line.slice(5).trimStart())
      .join('\n')

    if (!data) return false
    if (data === '[DONE]') return true

    let payload: unknown
    try {
      payload = JSON.parse(data)
    } catch {
      throw new Error('The chat service sent an invalid stream event.')
    }

    if (
      typeof payload !== 'object' ||
      payload === null ||
      !('text' in payload) ||
      typeof payload.text !== 'string'
    ) {
      throw new Error('The chat service sent an invalid response chunk.')
    }

    responseText += payload.text
    onText(payload.text)
    return false
  }

  try {
    while (true) {
      if (signal?.aborted) {
        throw new DOMException('The request was aborted.', 'AbortError')
      }
      const { done, value } = await reader.read()
      buffer += decoder.decode(value, { stream: !done })

      let boundary = buffer.search(/\r?\n\r?\n/)
      while (boundary !== -1) {
        const separator = buffer.match(/\r?\n\r?\n/)?.[0] ?? '\n\n'
        const event = buffer.slice(0, boundary)
        buffer = buffer.slice(boundary + separator.length)
        if (processEvent(event)) return responseText
        boundary = buffer.search(/\r?\n\r?\n/)
      }

      if (done) {
        if (buffer.trim()) processEvent(buffer)
        return responseText
      }
    }
  } finally {
    signal?.removeEventListener('abort', cancelReader)
    reader.releaseLock()
  }
}

function App() {
  const [messages, setMessages] = useState<Message[]>([])
  const [draft, setDraft] = useState('')
  const [selectedFile, setSelectedFile] = useState<File | null>(null)
  const [threadId, setThreadId] = useState(() => crypto.randomUUID())
  const [stage, setStage] = useState<RequestStage>(null)
  const [error, setError] = useState<string | null>(null)
  const fileInputRef = useRef<HTMLInputElement>(null)
  const endOfMessagesRef = useRef<HTMLDivElement>(null)
  const abortControllerRef = useRef<AbortController | null>(null)
  const requestInFlightRef = useRef(false)

  const isBusy = stage !== null

  useEffect(() => {
    endOfMessagesRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' })
  }, [messages, stage, error])

  useEffect(() => () => abortControllerRef.current?.abort(), [])

  const addMessage = (role: Message['role'], text: string) => {
    const id = crypto.randomUUID()
    setMessages((current) => [...current, { id, role, text }])
    return id
  }

  const clearSelectedFile = () => {
    setSelectedFile(null)
    if (fileInputRef.current) fileInputRef.current.value = ''
  }

  const startNewChat = () => {
    setMessages([])
    setDraft('')
    setError(null)
    clearSelectedFile()
    setThreadId(crypto.randomUUID())
  }

  const handleFileChange = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0]
    if (!file) return

    const extension = file.name.split('.').pop()?.toLowerCase()
    if (!extension || !supportedExtensions.includes(extension)) {
      setError('Choose a PDF file.')
      event.target.value = ''
      return
    }

    if (messages.length > 0) startNewChat()
    setError(null)
    setSelectedFile(file)
  }

  const handleSend = async (messageText: string) => {
    const question = messageText.trim()
    if (!question || requestInFlightRef.current) return
    requestInFlightRef.current = true

    const fileToUpload = selectedFile
    const formData = new FormData()
    formData.append('prompt', question)
    formData.append('thread_id', threadId)
    if (fileToUpload) formData.append('file', fileToUpload)

    let userMessageId: string | null = null
    let assistantMessageId: string | null = null
    let responseText = ''

    setError(null)
    setDraft('')
    userMessageId = addMessage('user', question)
    setStage('thinking')
    const abortController = new AbortController()
    abortControllerRef.current = abortController

    try {
      const { data } = await api.post<ReadableStream<Uint8Array>>('/chat/agent', formData, {
        adapter: 'fetch',
        headers: { Accept: 'text/event-stream' },
        responseType: 'stream',
        signal: abortController.signal,
      })

      if (!data || typeof data.getReader !== 'function') {
        throw new Error('The chat service did not return a readable response stream.')
      }

      assistantMessageId = addMessage('assistant', '')
      setStage('streaming')
      await readChatStream(data, (text) => {
        responseText += text
        setMessages((current) =>
          current.map((message) =>
            message.id === assistantMessageId
              ? { ...message, text: message.text + text }
              : message,
          ),
        )
      }, abortController.signal)

      if (!responseText.trim()) {
        throw new Error('The chat service returned an empty response.')
      }
    } catch (requestError) {
      const wasAborted =
        abortController.signal.aborted ||
        axios.isCancel(requestError) ||
        (requestError instanceof DOMException && requestError.name === 'AbortError')

      if (wasAborted) {
        setMessages((current) =>
          current.filter(
            (message) =>
              message.id !== userMessageId &&
              message.id !== assistantMessageId,
          ),
        )
        setDraft(question)
        setError(null)
        return
      }

      if (assistantMessageId && !responseText) {
        setMessages((current) => current.filter((message) => message.id !== assistantMessageId))
      }
      setDraft(question)
      setError(`Couldn't get a response: ${getErrorMessage(requestError)}`)
    } finally {
      requestInFlightRef.current = false
      if (abortControllerRef.current === abortController) {
        abortControllerRef.current = null
      }
      setStage(null)
    }
  }

  const abortRequest = () => {
    abortControllerRef.current?.abort()
  }

  const handleSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    void handleSend(draft)
  }

  const handleComposerKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault()
      void handleSend(draft)
    }
  }

  return (
    <main className="app-shell">
      <header className="topbar">
        <a className="brand" href="/" aria-label="Ragbot home">
          <span className="brand-mark" aria-hidden="true">
            <svg viewBox="0 0 32 32" fill="none">
              <path d="M8 9.5h16M8 16h10M8 22.5h7" />
              <circle cx="23" cy="21" r="4" />
              <path d="m26 24 2.5 2.5" />
            </svg>
          </span>
          <span>ragbot</span>
        </a>
        <div className="topbar-note">
          <span className="status-dot" />
          Your AI workspace
        </div>
        <button
          className="new-chat-button"
          disabled={isBusy}
          onClick={startNewChat}
          type="button"
        >
          New chat
        </button>
      </header>

      <section className="chat-panel" aria-label="Chat with Ragbot">
        <div className="conversation">
          {messages.length === 0 ? (
            <div className="welcome">
              <div className="welcome-icon" aria-hidden="true">
                <svg viewBox="0 0 48 48" fill="none">
                  <path d="M12 14h24M12 21h17M12 28h12" />
                  <path d="M31 31.5 35 35l7-8" />
                  <rect x="7.5" y="7.5" width="33" height="33" rx="11" />
                </svg>
              </div>
              <p className="eyebrow">A little more clarity, right away</p>
              <h1>Your ideas, grounded<br />in your documents.</h1>
              <p className="welcome-copy">
                Ask a question, explore an idea, or add a document to get answers
                with context.
              </p>
              <div className="suggestions" aria-label="Suggested questions">
                {suggestedQuestions.map((question) => (
                  <button
                    className="suggestion"
                    key={question}
                    onClick={() => void handleSend(question)}
                    type="button"
                  >
                    {question}
                    <span aria-hidden="true">↗</span>
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="message-list" aria-live="polite">
              {messages.map((message) => (
                <article className={`message message-${message.role}`} key={message.id}>
                  {message.role === 'assistant' && (
                    <span className="message-avatar" aria-hidden="true">r</span>
                  )}
                  <p className={`message-bubble${!message.text && stage === 'streaming' ? ' typing' : ''}`}>
                    {!message.text && stage === 'streaming' ? (
                      <>
                        <span className="typing-dots" aria-hidden="true"><i /><i /><i /></span>
                        Thinking…
                      </>
                    ) : message.text}
                  </p>
                </article>
              ))}
              {stage === 'thinking' && (
                <div className="message message-assistant" role="status">
                  <span className="message-avatar" aria-hidden="true">r</span>
                  <p className="message-bubble typing">
                    <span className="typing-dots" aria-hidden="true"><i /><i /><i /></span>
                    Thinking…
                  </p>
                </div>
              )}
              {error && <p className="error-notice" role="alert">{error}</p>}
              <div ref={endOfMessagesRef} />
            </div>
          )}
        </div>

        <div className="composer-wrap">
          {selectedFile && (
            <div className="context-indicator">
              <span className="context-icon" aria-hidden="true">✓</span>
              <span>
                Using <strong>{selectedFile.name}</strong> for this chat. Changing
                documents starts a new chat.
              </span>
            </div>
          )}
          {error && messages.length === 0 && <p className="error-notice" role="alert">{error}</p>}
          <form className="composer" onSubmit={handleSubmit}>
            {selectedFile && (
              <div className="file-chip">
                <span className="file-chip-icon" aria-hidden="true">▤</span>
                <span className="file-chip-name">{selectedFile.name}</span>
                <button
                  aria-label={`Remove ${selectedFile.name}`}
                  className="remove-file"
                  onClick={clearSelectedFile}
                  type="button"
                >
                  ×
                </button>
              </div>
            )}
            <label className="sr-only" htmlFor="chat-message">Message Ragbot</label>
            <textarea
              id="chat-message"
              onChange={(event) => setDraft(event.target.value)}
              onKeyDown={handleComposerKeyDown}
              placeholder="Ask anything..."
              rows={1}
              value={draft}
            />
            <div className="composer-actions">
              <input
                accept=".pdf"
                className="sr-only"
                onChange={handleFileChange}
                ref={fileInputRef}
                type="file"
              />
              <div className="composer-tools">
                <button
                  aria-label="Choose a document"
                  className="icon-button attach-button"
                  disabled={isBusy}
                  onClick={() => fileInputRef.current?.click()}
                  title="Add a document"
                  type="button"
                >
                  <svg viewBox="0 0 24 24" fill="none" aria-hidden="true">
                    <path d="m9 12.5 6.7-6.7a3 3 0 0 1 4.2 4.2l-8.5 8.5a5 5 0 0 1-7.1-7.1l8.5-8.5" />
                  </svg>
                  <span>Add document</span>
                </button>
              </div>
              <button
                aria-label={isBusy ? 'Stop response' : 'Send message'}
                className="send-button"
                disabled={!isBusy && (!draft.trim() && !selectedFile)}
                onClick={isBusy ? abortRequest : undefined}
                title={isBusy ? 'Stop response' : 'Send message'}
                type={isBusy ? 'button' : 'submit'}
              >
                {isBusy ? (
                  <svg viewBox="0 0 24 24" fill="none" aria-hidden="true">
                    <rect x="7" y="7" width="10" height="10" rx="1.5" />
                  </svg>
                ) : (
                  <svg viewBox="0 0 24 24" fill="none" aria-hidden="true">
                    <path d="M12 19V5m-6 6 6-6 6 6" />
                  </svg>
                )}
              </button>
            </div>
          </form>
          <p className="composer-footnote">
            {stage === 'streaming'
              ? 'Generating a response…'
              : 'Ragbot can make mistakes. Check important details.'}
          </p>
        </div>
      </section>
    </main>
  )
}

export default App
