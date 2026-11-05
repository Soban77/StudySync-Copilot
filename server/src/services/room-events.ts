type RoomEmitter = (roomId: string, event: string, payload: object) => void;
type UserEmitter = (userId: string, event: string, payload: object) => void;

let emitToRoom: RoomEmitter | undefined;
let emitToUser: UserEmitter | undefined;

export function setRoomEmitter(emitter: RoomEmitter): void {
  emitToRoom = emitter;
}

export function setUserEmitter(emitter: UserEmitter): void {
  emitToUser = emitter;
}

export function emitRoomEvent(roomId: string, event: string, payload: object): void {
  emitToRoom?.(roomId, event, payload);
}

export function emitUserEvent(userId: string, event: string, payload: object): void {
  emitToUser?.(userId, event, payload);
}
