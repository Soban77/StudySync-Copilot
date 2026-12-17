/** Persist document metadata after vector ingestion, compensating if persistence fails. */
export async function persistIngestedDocument<T>(input: {
  roomId: string;
  documentId: string;
  persist: () => Promise<T>;
  deleteVectors: (roomId: string, documentId: string) => Promise<void>;
}): Promise<T> {
  try {
    return await input.persist();
  } catch (error) {
    try {
      await input.deleteVectors(input.roomId, input.documentId);
    } catch (cleanupError) {
      console.error(
        `Could not clean up Chroma vectors for document ${input.documentId} in room ${input.roomId}:`,
        cleanupError,
      );
    }
    throw error;
  }
}
