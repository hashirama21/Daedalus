// tests/unit/test_status.cpp

#include "daedalus/core/status.hpp"
#include <gtest/gtest.h>

using namespace daedalus::core;

TEST(Status, DefaultIsOk) {
    Status s;
    EXPECT_TRUE(s.is_ok());
    EXPECT_FALSE(s.is_error());
}

TEST(Status, ErrorMessage) {
    auto s = Status::invalid_argument("bad dims");
    EXPECT_FALSE(s.is_ok());
    EXPECT_EQ(s.code(), StatusCode::InvalidArgument);
    EXPECT_EQ(s.message(), "bad dims");
}

TEST(Status, ParseError) {
    auto s = Status::parse_error("unexpected EOF");
    EXPECT_EQ(s.code(), StatusCode::ParseError);
}

TEST(Status, BoolConversion) {
    EXPECT_TRUE(static_cast<bool>(Status::make_ok()));
    EXPECT_FALSE(static_cast<bool>(Status::internal("oops")));
}

TEST(Result, SuccessPath) {
    Result<int> r{42};
    ASSERT_TRUE(r.is_ok());
    EXPECT_EQ(r.value(), 42);
    EXPECT_EQ(*r, 42);
}

TEST(Result, ErrorPath) {
    Result<int> r{Status::internal("boom")};
    EXPECT_FALSE(r.is_ok());
    EXPECT_EQ(r.status().code(), StatusCode::InternalError);
}

TEST(Result, BoolConversion) {
    Result<std::string> ok{std::string("hello")};
    EXPECT_TRUE(static_cast<bool>(ok));

    Result<std::string> err{Status::unimplemented("nope")};
    EXPECT_FALSE(static_cast<bool>(err));
}

static Result<int> double_if_positive(int x) {
    if (x <= 0) return Status::invalid_argument("must be positive");
    return x * 2;
}

TEST(Result, ChainOnSuccess) {
    auto r = double_if_positive(5);
    ASSERT_TRUE(r.is_ok());
    EXPECT_EQ(*r, 10);
}

TEST(Result, ChainOnError) {
    auto r = double_if_positive(-3);
    EXPECT_FALSE(r.is_ok());
    EXPECT_EQ(r.status().code(), StatusCode::InvalidArgument);
}
