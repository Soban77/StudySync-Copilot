import { useState } from "react";
import { Check, LoaderCircle, X } from "lucide-react";
import type {
  QuizAttempt,
  QuizOption,
  QuizReviewItem,
} from "./types";

type SubmissionResult = {
  attempt: QuizAttempt;
  review: QuizReviewItem[];
  unscored: boolean;
};
type QuizInterfaceProps = {
  attempt: QuizAttempt;
  onSubmit: (
    answers: Array<{ questionIndex: number; selectedOption: QuizOption | null }>,
    status: "COMPLETED" | "EXITED_EARLY",
    scoreAttempted: boolean,
  ) => Promise<SubmissionResult>;
  onClose: () => void;
};

const optionLabels: QuizOption[] = ["A", "B", "C", "D"];

export default function QuizInterface({
  attempt,
  onSubmit,
  onClose,
}: QuizInterfaceProps) {
  const [questionIndex, setQuestionIndex] = useState(0);
  const [answers, setAnswers] = useState<Record<number, QuizOption>>({});
  const [showExitActions, setShowExitActions] = useState(false);
  const [result, setResult] = useState<SubmissionResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  const currentQuestion = attempt.questions[questionIndex];
  const answeredCount = Object.keys(answers).length;

  async function submit(
    status: "COMPLETED" | "EXITED_EARLY",
    scoreAttempted: boolean,
  ) {
    setBusy(true);
    setError("");
    try {
      const submitted = await onSubmit(
        attempt.questions.map((_, index) => ({
          questionIndex: index,
          selectedOption: answers[index] ?? null,
        })),
        status,
        scoreAttempted,
      );
      setResult(submitted);
      setShowExitActions(false);
    } catch (submitError) {
      setError(submitError instanceof Error ? submitError.message : "The quiz could not be submitted.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="quiz-overlay" role="presentation">
      <section className="quiz-dialog" role="dialog" aria-modal="true" aria-labelledby="quiz-title">
        <header className="quiz-dialog-header">
          <div>
            <span className="eyebrow">{attempt.mode === "followup" ? "QUICK CHECK" : "DOCUMENT QUIZ"}</span>
            <h2 id="quiz-title">{result ? "Quiz review" : "StudySpace quiz"}</h2>
          </div>
          <button className="subtle-icon" onClick={() => result ? onClose() : setShowExitActions(true)} aria-label="Exit quiz">
            <X size={18} />
          </button>
        </header>

        {result ? (
          <div className="quiz-review">
            {result.unscored ? (
              <p>This attempt was exited without scoring.</p>
            ) : (
              <div className="quiz-score">
                <strong>{result.attempt.correctCount}/{result.attempt.attemptedCount}</strong>
                <span>correct · {result.attempt.scorePct ?? 0}%</span>
              </div>
            )}
            {result.review.map((item) => (
              <article className={`quiz-review-item ${item.correct ? "quiz-answer-correct" : "quiz-answer-wrong"}`} key={item.questionIndex}>
                <strong>Question {item.questionIndex + 1}</strong>
                <p>{item.question}</p>
                <p>Your answer: {item.selectedOption
                  ? `${item.selectedOption}. ${item.options[optionLabels.indexOf(item.selectedOption)]}`
                  : "Not answered"}</p>
                <p>Correct answer: {item.correctOption}. {item.options[optionLabels.indexOf(item.correctOption)]}</p>
                <p className="quiz-explanation"><strong>Explanation:</strong> {item.explanation}</p>
                {item.page_anchor && <small className="quiz-source-anchor">{item.page_anchor.filename}, p. {item.page_anchor.page}</small>}
              </article>
            ))}
            <button className="button-primary quiz-primary-action" onClick={onClose}>
              <Check size={15} /> Done
            </button>
          </div>
        ) : (
          <>
            <div className="quiz-progress-row">
              <span>Question {questionIndex + 1} of {attempt.totalQuestions}</span>
              <span>{answeredCount} answered</span>
            </div>
            <div className="quiz-progress-track">
              <span style={{ width: `${((questionIndex + 1) / attempt.totalQuestions) * 100}%` }} />
            </div>
            {currentQuestion && (
              <div className="quiz-question-panel">
                <h3>{currentQuestion.question}</h3>
                {currentQuestion.beyond_pdf && <span className="supplementary-badge">Beyond the PDF</span>}
                {currentQuestion.page_anchor && <small className="quiz-source-anchor">{currentQuestion.page_anchor.filename}, p. {currentQuestion.page_anchor.page}</small>}
                <div className="quiz-options">
                  {currentQuestion.options.map((option, index) => {
                    const label = optionLabels[index];
                    return (
                      <button
                        key={`${label}-${option}`}
                        className={`quiz-option ${answers[questionIndex] === label ? "quiz-option-selected" : ""}`}
                        aria-pressed={answers[questionIndex] === label}
                        onClick={() => setAnswers((current) => ({ ...current, [questionIndex]: label }))}
                      >
                        <span>{label}</span>{option}
                      </button>
                    );
                  })}
                </div>
              </div>
            )}
            {error && <p className="quiz-error" role="alert">{error}</p>}
            {showExitActions ? (
              <div className="quiz-exit-actions">
                <p>Would you like to keep the progress from your attempted questions?</p>
                <button className="button-primary" disabled={busy || !answeredCount} onClick={() => submit("EXITED_EARLY", true)}>
                  {busy ? <LoaderCircle className="spin" size={15} /> : null} Score Attempted Questions &amp; Exit
                </button>
                <button className="quiz-secondary-action" disabled={busy} onClick={() => submit("EXITED_EARLY", false)}>
                  Exit Without Scoring
                </button>
                <button className="quiz-text-action" disabled={busy} onClick={() => setShowExitActions(false)}>Return to quiz</button>
              </div>
            ) : (
              <footer className="quiz-actions">
                <button className="quiz-secondary-action" onClick={() => setShowExitActions(true)}>Exit quiz</button>
                <div>
                  <button className="quiz-secondary-action" disabled={questionIndex === 0} onClick={() => setQuestionIndex((index) => index - 1)}>Previous</button>
                  {questionIndex < attempt.totalQuestions - 1 ? (
                    <button className="button-primary" onClick={() => setQuestionIndex((index) => index + 1)}>Next</button>
                  ) : (
                    <button className="button-primary" disabled={busy || answeredCount !== attempt.totalQuestions} onClick={() => submit("COMPLETED", true)}>
                      {busy ? <LoaderCircle className="spin" size={15} /> : null} Submit quiz
                    </button>
                  )}
                </div>
              </footer>
            )}
          </>
        )}
      </section>
    </div>
  );
}
