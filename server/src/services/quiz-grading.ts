export type QuizOption = "A" | "B" | "C" | "D";
export type QuizQuestion = {
  question: string;
  options: string[];
  correct_option: QuizOption;
  explanation: string;
  beyond_pdf?: boolean;
  source_doc_id?: string;
  page_anchor?: { document_id: string; filename: string; page: number };
};
export type QuizAnswer = {
  questionIndex: number;
  selectedOption: QuizOption | null;
};

export function gradeQuizAttempt(
  questions: QuizQuestion[],
  answers: QuizAnswer[],
  status: "COMPLETED" | "EXITED_EARLY",
  scoreAttempted: boolean,
) {
  const answerByIndex = new Map(answers.map((answer) => [answer.questionIndex, answer.selectedOption]));
  const attempted = questions.flatMap((question, questionIndex) => {
    const selectedOption = answerByIndex.get(questionIndex) ?? null;
    return selectedOption === null ? [] : [{ question, questionIndex, selectedOption }];
  });
  if (status === "COMPLETED" && attempted.length !== questions.length) {
    throw new Error("All questions must be answered before completing the quiz");
  }
  const correctCount = scoreAttempted
    ? attempted.filter(({ question, selectedOption }) => question.correct_option === selectedOption).length
    : 0;
  const denominator = status === "COMPLETED" ? questions.length : attempted.length;
  const scorePct = scoreAttempted && denominator > 0
    ? Math.round((correctCount / denominator) * 10000) / 100
    : null;
  const review = questions.map((question, questionIndex) => {
    const selectedOption = answerByIndex.get(questionIndex) ?? null;
    return {
      questionIndex,
      question: question.question,
      options: question.options,
      selectedOption,
      correctOption: question.correct_option,
      correct: selectedOption !== null && question.correct_option === selectedOption,
      explanation: question.explanation,
      ...(question.source_doc_id ? { source_doc_id: question.source_doc_id } : {}),
      ...(question.page_anchor ? { page_anchor: question.page_anchor } : {}),
    };
  });
  return {
    attemptedCount: attempted.length,
    correctCount,
    scorePct,
    review,
    answers: questions.map((_, questionIndex) => ({
      questionIndex,
      selectedOption: answerByIndex.get(questionIndex) ?? null,
    })),
  };
}
