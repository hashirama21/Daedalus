// tests/unit/test_shape.cpp

#include "daedalus/core/shape.hpp"
#include <gtest/gtest.h>

using namespace daedalus::core;

TEST(Shape, DefaultIsEmpty) {
    Shape s;
    EXPECT_EQ(s.rank(), 0);
    EXPECT_TRUE(s.is_scalar());
}

TEST(Shape, InitializerList) {
    Shape s{1, 3, 224, 224};
    EXPECT_EQ(s.rank(), 4);
    EXPECT_EQ(s[0], 1);
    EXPECT_EQ(s[1], 3);
    EXPECT_EQ(s[2], 224);
    EXPECT_EQ(s[3], 224);
}

TEST(Shape, NumElements_Static) {
    Shape s{2, 3, 4};
    auto ne = s.num_elements();
    ASSERT_TRUE(ne.has_value());
    EXPECT_EQ(*ne, 24);
}

TEST(Shape, NumElements_Dynamic) {
    Shape s{kDynamic, 3, 224, 224};
    EXPECT_FALSE(s.num_elements().has_value());
    EXPECT_TRUE(s.has_dynamic_dims());
}

TEST(Shape, FullyStatic) {
    EXPECT_TRUE(Shape({1, 2, 3}).fully_static());
    EXPECT_FALSE(Shape({1, kDynamic, 3}).fully_static());
}

TEST(Shape, ToString) {
    EXPECT_EQ(Shape({1, 3, 224, 224}).to_string(), "[1, 3, 224, 224]");
    EXPECT_EQ(Shape({kDynamic, 3}).to_string(), "[?, 3]");
    EXPECT_EQ(Shape{}.to_string(), "[]");
}

TEST(Shape, Equality) {
    EXPECT_EQ(Shape({1, 2}), Shape({1, 2}));
    EXPECT_NE(Shape({1, 2}), Shape({2, 1}));
}

TEST(Shape, WithBatch) {
    Shape s = Shape({1, 3, 224, 224}).with_batch(8);
    EXPECT_EQ(s[0], 8);
    EXPECT_EQ(s[1], 3);
}

TEST(Shape, DynamicBatchFactory) {
    Shape s = dynamic_batch({3, 224, 224});
    EXPECT_EQ(s.rank(), 4);
    EXPECT_EQ(s[0], kDynamic);
    EXPECT_EQ(s[1], 3);
}

TEST(Broadcast, TrailingAlignment) {
    auto out = broadcast_shapes(Shape{2, 3}, Shape{3});
    ASSERT_TRUE(out.has_value());
    EXPECT_EQ(*out, Shape({2, 3}));
}

TEST(Broadcast, BothDirections) {
    auto out = broadcast_shapes(Shape{2, 1}, Shape{1, 3});
    ASSERT_TRUE(out.has_value());
    EXPECT_EQ(*out, Shape({2, 3}));
}

TEST(Broadcast, Scalar) {
    auto out = broadcast_shapes(Shape{}, Shape{2, 3});
    ASSERT_TRUE(out.has_value());
    EXPECT_EQ(*out, Shape({2, 3}));
}

TEST(Broadcast, Identity) {
    auto out = broadcast_shapes(Shape{4, 5}, Shape{4, 5});
    ASSERT_TRUE(out.has_value());
    EXPECT_EQ(*out, Shape({4, 5}));
}

TEST(Broadcast, Incompatible) {
    EXPECT_FALSE(broadcast_shapes(Shape{2, 3}, Shape{4}).has_value());
    EXPECT_FALSE(broadcast_shapes(Shape{2, 3}, Shape{2, 2}).has_value());
}

TEST(Broadcast, DynamicDims) {
    auto out = broadcast_shapes(Shape{kDynamic, 3}, Shape{3});
    ASSERT_TRUE(out.has_value());
    EXPECT_EQ((*out)[0], kDynamic);
    EXPECT_EQ((*out)[1], 3);

    auto out2 = broadcast_shapes(Shape{kDynamic}, Shape{5});
    ASSERT_TRUE(out2.has_value());
    EXPECT_EQ((*out2)[0], kDynamic);
}
