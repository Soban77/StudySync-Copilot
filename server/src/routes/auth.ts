import { Router } from "express";
import { signIn, signUp } from "../services/auth";

export const authRouter = Router();

authRouter.post("/signup", async (req, res, next) => {
  try {
    res.status(201).json(await signUp(req.body));
  } catch (error) {
    next(error);
  }
});

authRouter.post("/login", async (req, res, next) => {
  try {
    res.json(await signIn(req.body));
  } catch (error) {
    next(error);
  }
});
